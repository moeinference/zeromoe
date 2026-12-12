"""Zero-Dependency `asyncio` `/v1` Inference Server (`0` commodity parsers, strict `chat_template` passthrough)."""

from __future__ import annotations

import asyncio
import json
import resource
import sys
import time
import uuid
from typing import Any

from zeromoe.kernels import HAS_TORCH
from zeromoe.serve.tokenizer_jinja import (
    MultimodalNotSupportedError,
    SlabTokenizer,
    parse_qwen_response,
)
from zeromoe.speculate import CascadedSpecEngine


def _current_rss_gb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    rss_bytes = float(ru) if sys.platform == "darwin" else float(ru) * 1024.0
    return round(rss_bytes / (1024.0**3), 2)


def _current_vram_gb(backend: str) -> tuple[float, float]:
    if backend != "torch" or not HAS_TORCH:
        return 0.0, 0.0
    import torch

    if not torch.cuda.is_available():
        return 0.0, 0.0
    alloc = torch.cuda.memory_allocated() / (1024.0**3)
    total = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
    return round(alloc, 2), round(total, 2)


def active_runtime_profile(model: Any) -> str:
    """Resolve the effective loaded runtime profile (`L | N | M | S`) from live pool & bit-plane state."""
    pool = getattr(model, "pool", None)
    manifest = getattr(model, "manifest", None)
    if getattr(model, "is_nested_4bit", False) or getattr(pool, "policy", "") == "nested-4bit":
        return "N"
    hot_cap = int(getattr(pool, "hot_cap", 0))
    warm_cap = int(getattr(pool, "warm_cap", 0))
    if hot_cap > 0 and warm_cap == 0 and bool(getattr(model, "is_mode_a", False)):
        return "L"
    if hot_cap == 0 and (bool(getattr(manifest, "hi_only", False)) or not bool(getattr(model, "is_mode_a", True))):
        return "S"
    if hot_cap == 0 and warm_cap > 0:
        return "S"
    return str(getattr(manifest, "profile", "M") or "M")


_ZEROMOE_LIGHT_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
    '<rect width="512" height="512" rx="96" fill="#F6F6F3"/>'
    '<g fill="#DDDDD6">'
    '<rect x="218" y="116" width="76" height="76" rx="14"/>'
    '<rect x="320" y="116" width="76" height="76" rx="14"/>'
    '<rect x="116" y="218" width="76" height="76" rx="14"/>'
    '<rect x="218" y="218" width="76" height="76" rx="14"/>'
    '<rect x="320" y="218" width="76" height="76" rx="14"/>'
    '<rect x="116" y="320" width="76" height="76" rx="14"/>'
    '<rect x="218" y="320" width="76" height="76" rx="14"/>'
    "</g>"
    '<path d="M 68 154 L 336 154 Q 358 154 342 170 L 170 342 Q 154 358 176 358 L 330 358" '
    'fill="none" stroke="#111214" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="68" cy="154" r="14" fill="#111214"/>'
    '<rect x="116" y="116" width="76" height="76" rx="14" fill="#F04E23"/>'
    '<rect x="320" y="320" width="76" height="76" rx="14" fill="#F04E23"/>'
    '<circle cx="154" cy="154" r="9" fill="#F6F6F3"/>'
    '<circle cx="358" cy="358" r="9" fill="#F6F6F3"/>'
    "</svg>"
)

_CORS_HEADERS = (
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
)


def render_web_console_html(status: dict[str, Any]) -> str:
    """Render zero-dependency Swiss web console (`GET /`) with the light ZeroMoE icon and live streaming chat."""
    from zeromoe import __version__

    mid = status.get("model_id", "ZeroMoE")
    prof = status.get("profile", "M")
    backend = status.get("backend", "-")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>ZeroMoE v{__version__} · {mid}</title>
  <link rel="icon" type="image/svg+xml" href="/favicon.svg">
  <style>
    :root {{ --bg:#F6F6F3; --card:#FAFAF8; --line:#E4E4DE; --ink:#111214; --muted:#686C77; --orange:#F04E23; }}
    * {{ box-sizing:border-box; }}
    body {{
      margin:0; background:var(--bg); color:var(--ink);
      font:14px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text","Inter",sans-serif;
    }}
    .wrap {{ max-width:980px; margin:0 auto; padding:28px 20px 48px; }}
    header {{ display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:20px; }}
    .brand {{ display:flex; align-items:center; gap:14px; }}
    .brand svg {{ width:48px; height:48px; flex:none; border:1px solid var(--line); border-radius:11px; }}
    .kicker {{
      font:600 11px/1 "SF Mono","JetBrains Mono",ui-monospace,monospace;
      letter-spacing:1.3px; color:var(--orange);
    }}
    h1 {{ margin:3px 0 0; font-size:24px; letter-spacing:-0.6px; }}
    .pill {{
      font:500 12px/1 "SF Mono",ui-monospace,monospace; padding:7px 11px;
      border-radius:8px; background:var(--card); border:1px solid var(--line); color:var(--muted);
    }}
    .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:16px; }}
    @media (max-width:720px) {{ .grid {{ grid-template-columns:repeat(2,1fr); }} }}
    .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }}
    .lbl {{ font:500 11px/1 "SF Mono",ui-monospace,monospace; color:var(--muted); text-transform:uppercase; }}
    .val {{ font-size:24px; font-weight:650; letter-spacing:-0.7px; margin-top:6px; }}
    .bar {{ height:6px; background:#E7E7E0; border-radius:3px; overflow:hidden; margin-top:8px; }}
    .bar > i {{ display:block; height:100%; background:var(--orange); width:0%; transition:width .25s ease; }}
    .chat {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; }}
    #log {{
      min-height:220px; max-height:420px; overflow-y:auto; white-space:pre-wrap;
      font:13.5px/1.55 "SF Mono","JetBrains Mono",ui-monospace,monospace; padding:4px 2px 12px;
    }}
    .msg-u {{ color:var(--muted); margin:10px 0 4px; }}
    .msg-a {{ color:var(--ink); margin:0 0 12px; }}
    form {{ display:flex; gap:8px; border-top:1px solid var(--line); padding-top:12px; }}
    input {{
      flex:1; padding:10px 12px; border:1px solid var(--line); border-radius:8px;
      background:#FFF; font:inherit; color:var(--ink); outline:none;
    }}
    input:focus {{ border-color:var(--orange); }}
    button {{
      padding:10px 16px; border:0; border-radius:8px; background:var(--orange);
      color:#FFF; font-weight:600; cursor:pointer;
    }}
    button.sec {{ background:#ECECE6; color:var(--ink); }}
    .foot {{ margin-top:14px; font:12px/1.5 "SF Mono",ui-monospace,monospace; color:var(--muted); }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        {_ZEROMOE_LIGHT_ICON_SVG}
        <div>
          <div class="kicker">MOE INFERENCE LAB · V{__version__}</div>
          <h1>ZeroMoE</h1>
        </div>
      </div>
      <div class="pill" id="meta">{mid} · Profile {prof} · {backend}</div>
    </header>
    <div class="grid">
      <div class="card"><div class="lbl">Decode Speed</div><div class="val" id="tps">0.0 tok/s</div></div>
      <div class="card"><div class="lbl">Spec Verify</div><div class="val" id="tpv">1.00x</div></div>
      <div class="card"><div class="lbl">Radix Prefix Hit</div><div class="val" id="rad">0.0%</div></div>
      <div class="card">
        <div class="lbl">Tier 0 Hot-4bit Hit</div><div class="val" id="hot">0.0%</div>
        <div class="bar"><i id="hotbar"></i></div>
      </div>
    </div>
    <div class="chat">
      <div id="log">Ready. Send a prompt below or point any OpenAI SDK client at /v1/chat/completions.</div>
      <form id="f">
        <input id="q" placeholder="Ask {mid} anything..." autocomplete="off">
        <button type="submit" id="go">Send</button>
        <button type="button" class="sec" id="clr">Clear</button>
      </form>
    </div>
    <div class="foot">API: POST /v1/chat/completions · GET /v1/models · GET /v1/metrics · Terminal TUI: zmoe top</div>
  </div>
  <script>
    const msgs = [], log = document.getElementById('log'), q = document.getElementById('q');
    async function poll() {{
      try {{
        const m = await (await fetch('/v1/metrics')).json();
        document.getElementById('tps').textContent = (m.last_tok_per_sec || 0).toFixed(1) + ' tok/s';
        document.getElementById('tpv').textContent = (m.last_tokens_per_verify || 1).toFixed(2) + 'x';
        const rm = m.radix_matched_tokens || 0, rc = m.radix_computed_tokens || 0;
        document.getElementById('rad').textContent = ((rm / Math.max(1, rm + rc)) * 100).toFixed(1) + '%';
        const t0 = m.tier0_hot_hits || 0, tot = Math.max(1, t0 + (m.tier1_warm_hits||0) + (m.tier2_ssd_hits||0));
        const pct = ((t0 / tot) * 100).toFixed(1) + '%';
        document.getElementById('hot').textContent = pct;
        document.getElementById('hotbar').style.width = pct;
      }} catch (_) {{}}
    }}
    document.getElementById('clr').onclick = () => {{ msgs.length = 0; log.textContent = 'Cleared.'; }};
    document.getElementById('f').onsubmit = async (e) => {{
      e.preventDefault();
      const text = q.value.trim(); if (!text) return;
      if (!msgs.length) log.textContent = '';
      q.value = ''; msgs.push({{role:'user', content:text}});
      const u = document.createElement('div'); u.className = 'msg-u'; u.textContent = '>>> ' + text; log.appendChild(u);
      const a = document.createElement('div'); a.className = 'msg-a'; log.appendChild(a);
      const r = await fetch('/v1/chat/completions', {{
        method:'POST', headers:{{'Content-Type':'application/json'}},
        body: JSON.stringify({{messages: msgs, stream: true, max_tokens: 512}})
      }});
      const reader = r.body.getReader(), dec = new TextDecoder(); let buf = '', full = '';
      while (true) {{
        const {{value, done}} = await reader.read(); if (done) break;
        buf += dec.decode(value, {{stream:true}});
        const parts = buf.split('\\n\\n'); buf = parts.pop() || '';
        for (const p of parts) {{
          const line = p.trim(); if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
          try {{
            const d = JSON.parse(line.slice(6)).choices?.[0]?.delta?.content || '';
            full += d; a.textContent = full; log.scrollTop = log.scrollHeight;
          }} catch (_) {{}}
        }}
      }}
      msgs.push({{role:'assistant', content: full}}); poll();
    }};
    poll(); setInterval(poll, 1500);
  </script>
</body>
</html>
"""


def build_engine_status(
    engine: CascadedSpecEngine,
    *,
    server_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pool_t = engine.model.pool.telemetry
    rad_t = engine.state_cache.telemetry
    vram_alloc, vram_total = _current_vram_gb(engine.model.backend)
    pol = getattr(engine, "survival_policy", None)
    status: dict[str, Any] = {
        "model_id": engine.model.manifest.model_id,
        "model_type": engine.model.manifest.model_type,
        "profile": active_runtime_profile(engine.model),
        "slab_profile": engine.model.manifest.profile,
        "backend": engine.model.backend,
        "execution_mode": "mode_a_whole_graph" if engine.model.is_mode_a else "mode_b_nvme_stream",
        "spec_regime": getattr(pol, "regime", "default"),
        "num_layers": engine.model.manifest.num_layers,
        "num_experts": engine.model.manifest.num_experts,
        "top_k": engine.model.manifest.top_k,
        "hot_4bit_slots_per_layer": engine.model.pool.hot_cap,
        "warm_2bit_slots_per_layer": engine.model.pool.warm_cap,
        "tier0_hot_hits": pool_t.tier0_hot_hits,
        "tier1_warm_hits": pool_t.tier1_warm_hits,
        "tier2_ssd_hits": pool_t.tier2_ssd_hits,
        "tier2_turbo_pruned": pool_t.tier2_turbo_pruned,
        "lfu_promotions_to_4bit": pool_t.lfu_promotions_to_4bit,
        "nvme_bytes_read": pool_t.nvme_bytes_read,
        "radix_matched_tokens": rad_t.matched_tokens,
        "radix_computed_tokens": rad_t.computed_tokens,
        "rss_gb": _current_rss_gb(),
        "vram_allocated_gb": vram_alloc,
        "vram_total_gb": vram_total,
    }
    if server_metrics is not None:
        status.update(server_metrics)
    return status


class RawAsyncHttpServer:
    """Minimal HTTP/1.1 `/v1/completions` & `/v1/chat/completions` server (~150 LOC, stdlib `asyncio` only)."""

    def __init__(self, engine: CascadedSpecEngine, tokenizer: SlabTokenizer) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self._lock = asyncio.Lock()
        self._started_at = time.monotonic()
        self._requests_served = 0
        self._total_tokens_generated = 0
        self._last_tok_per_sec = 0.0
        self._last_prefill_ms = 0.0
        self._last_tokens_per_verify = 1.0

    def _record_result(self, res: Any) -> None:
        self._requests_served += 1
        self._total_tokens_generated += len(getattr(res, "output_tokens", ()))
        self._last_tok_per_sec = float(getattr(res, "tok_per_sec", 0.0))
        self._last_prefill_ms = float(getattr(res, "prefill_ms", 0.0))
        self._last_tokens_per_verify = float(getattr(res, "mean_tokens_per_verify", 1.0))

    def _metrics_snapshot(self) -> dict[str, Any]:
        return build_engine_status(
            self.engine,
            server_metrics={
                "uptime_s": round(time.monotonic() - self._started_at, 1),
                "requests_served": self._requests_served,
                "total_tokens_generated": self._total_tokens_generated,
                "last_tok_per_sec": round(self._last_tok_per_sec, 2),
                "last_prefill_ms": round(self._last_prefill_ms, 1),
                "last_tokens_per_verify": round(self._last_tokens_per_verify, 2),
            },
        )

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        headers_sent = False
        try:
            req_line = await reader.readline()
            if not req_line:
                return
            parts = req_line.decode("latin-1").strip().split()
            if len(parts) < 2:
                return
            method, path = parts[0].upper(), parts[1].split("?", 1)[0]

            content_length = 0
            while True:
                hline = await reader.readline()
                if not hline or hline in (b"\r\n", b"\n"):
                    break
                text_h = hline.decode("latin-1")
                if text_h.lower().startswith("content-length:"):
                    content_length = int(text_h.split(":", 1)[1].strip())

            raw_body = await reader.readexactly(content_length) if content_length > 0 else b""
            headers_sent = await self._dispatch(method, path, raw_body, writer)
        except Exception as exc:  # pragma: no cover
            if headers_sent:
                err_ev = json.dumps({"error": {"message": str(exc), "type": "server_error"}})
                writer.write(f"data: {err_ev}\n\ndata: [DONE]\n\n".encode())
                await writer.drain()
            else:
                await self._send_json(writer, 500, {"error": {"message": str(exc), "type": "server_error"}})
        finally:
            writer.close()
            await writer.wait_closed()

    async def _send_bytes(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        reason = {
            200: "OK",
            204: "No Content",
            400: "Bad Request",
            404: "Not Found",
            500: "Internal Server Error",
        }.get(status, "Error")
        hdr = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"{_CORS_HEADERS}"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(hdr + body)
        await writer.drain()

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]) -> None:
        body = (json.dumps(payload) + "\n").encode("utf-8")
        await self._send_bytes(writer, status, "application/json", body)

    async def _dispatch(self, method: str, path: str, raw_body: bytes, writer: asyncio.StreamWriter) -> bool:
        if method == "OPTIONS":
            await self._send_bytes(writer, 204, "text/plain; charset=utf-8", b"")
            return True

        if method == "GET" and path in ("/favicon.svg", "/favicon.ico"):
            await self._send_bytes(writer, 200, "image/svg+xml; charset=utf-8", _ZEROMOE_LIGHT_ICON_SVG.encode("utf-8"))
            return True

        if method == "GET" and path == "/":
            html = render_web_console_html(self._metrics_snapshot()).encode("utf-8")
            await self._send_bytes(writer, 200, "text/html; charset=utf-8", html)
            return True

        if method == "GET" and path in ("/health", "/v1/metrics"):
            await self._send_json(writer, 200, {"status": "ok", **self._metrics_snapshot()})
            return True

        if method == "GET" and path == "/v1/models":
            mid = self.engine.model.manifest.model_id
            await self._send_json(writer, 200, {"object": "list", "data": [{"id": mid, "object": "model"}]})
            return True

        if method == "POST" and path in ("/v1/completions", "/v1/chat/completions"):
            try:
                req = json.loads(raw_body.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                await self._send_json(writer, 400, {"error": {"message": "Invalid JSON body"}})
                return True

            is_chat = path == "/v1/chat/completions"
            req_tools = req.get("tools") if is_chat else None
            try:
                if is_chat:
                    prompt_str = self.tokenizer.render_chat_prompt(
                        req.get("messages", []),
                        tools=req_tools,
                        add_generation_prompt=bool(req.get("add_generation_prompt", True)),
                        enable_thinking=req.get("enable_thinking"),
                    )
                    prompt_ids = self.tokenizer.encode(prompt_str)
                else:
                    raw_p = req.get("prompt", "")
                    if isinstance(raw_p, list) and all(isinstance(x, int) for x in raw_p):
                        prompt_ids = [int(x) for x in raw_p]
                    else:
                        prompt_ids = self.tokenizer.encode(str(raw_p))
            except MultimodalNotSupportedError as mm_err:
                await self._send_json(
                    writer,
                    400,
                    {"error": {"message": str(mm_err), "type": "invalid_request_error", "code": "multimodal_disabled"}},
                )
                return True

            raw_max = req.get("max_tokens") if req.get("max_tokens") is not None else req.get("max_completion_tokens")
            max_toks = int(raw_max if raw_max is not None else 2048)
            temp = float(req.get("temperature", 0.0))
            allowed_ids = req.get("allowed_token_ids")
            seed_text = req.get("reference_file_text")
            seed_ids = self.tokenizer.encode(seed_text) if isinstance(seed_text, str) and seed_text else None
            req_id = f"zmoe-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            mid = self.engine.model.manifest.model_id

            if req.get("stream", False):
                hdr = (
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    f"{_CORS_HEADERS}"
                    "Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
                ).encode("latin-1")
                writer.write(hdr)
                await writer.drain()

                def _write_sse_choice(choice_obj: dict[str, Any]) -> None:
                    ev = {
                        "id": req_id,
                        "object": "chat.completion.chunk" if is_chat else "text_completion",
                        "created": created,
                        "model": mid,
                        "choices": [choice_obj],
                    }
                    writer.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())

                if is_chat:
                    _write_sse_choice(
                        {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
                    )

                emitted_ids: list[int] = []
                sent_chars = 0
                in_tool_capture = False

                def _emit_live_chunk(c_ids: list[int]) -> None:
                    nonlocal sent_chars, in_tool_capture
                    emitted_ids.extend(c_ids)
                    if in_tool_capture:
                        return
                    full_s = self.tokenizer.decode(emitted_ids)
                    if is_chat:
                        tc_pos = full_s.find("<tool_call>")
                        if tc_pos != -1:
                            if tc_pos > sent_chars:
                                pre = full_s[sent_chars:tc_pos]
                                if pre:
                                    _write_sse_choice({"index": 0, "delta": {"content": pre}, "finish_reason": None})
                                sent_chars = tc_pos
                            in_tool_capture = True
                            return
                        # Hold back potential partial `<tool_call>` tag prefix at stream tail (`<`, `<tool`, ...)
                        guard_pos = len(full_s)
                        for pfx_len in range(min(11, len(full_s) - sent_chars), 0, -1):
                            if "<tool_call>".startswith(full_s[-pfx_len:]):
                                guard_pos = len(full_s) - pfx_len
                                break
                        if guard_pos > sent_chars:
                            piece = full_s[sent_chars:guard_pos]
                            sent_chars = guard_pos
                            _write_sse_choice({"index": 0, "delta": {"content": piece}, "finish_reason": None})
                    else:
                        if len(full_s) > sent_chars:
                            piece = full_s[sent_chars:]
                            sent_chars = len(full_s)
                            _write_sse_choice({"index": 0, "text": piece, "finish_reason": None})

                async with self._lock:
                    res = self.engine.generate(
                        prompt_ids,
                        max_new_tokens=max_toks,
                        temperature=temp,
                        eos_token_ids=self.tokenizer.eos_token_ids,
                        seed_reference_tokens=seed_ids,
                        allowed_token_ids=allowed_ids,
                        on_tokens=_emit_live_chunk,
                    )
                self._record_result(res)

                full_final = self.tokenizer.decode(res.output_tokens)
                finish_reason = "length" if len(res.output_tokens) >= max_toks else "stop"
                if is_chat:
                    _, _, tool_calls = parse_qwen_response(full_final, tools=req_tools)
                    if tool_calls:
                        finish_reason = "tool_calls"
                        for tc_idx, tc in enumerate(tool_calls):
                            _write_sse_choice(
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": tc_idx,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": tc["function"],
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            )
                    elif not in_tool_capture and len(full_final) > sent_chars:
                        rem = full_final[sent_chars:]
                        if rem:
                            _write_sse_choice({"index": 0, "delta": {"content": rem}, "finish_reason": None})
                    _write_sse_choice({"index": 0, "delta": {}, "finish_reason": finish_reason})
                else:
                    _write_sse_choice({"index": 0, "text": "", "finish_reason": finish_reason})

                stream_opts = req.get("stream_options") or {}
                if isinstance(stream_opts, dict) and stream_opts.get("include_usage"):
                    u_ev = {
                        "id": req_id,
                        "object": "chat.completion.chunk" if is_chat else "text_completion",
                        "created": created,
                        "model": mid,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(res.output_tokens),
                            "total_tokens": len(prompt_ids) + len(res.output_tokens),
                        },
                    }
                    writer.write(f"data: {json.dumps(u_ev)}\n\n".encode())
                writer.write(b"data: [DONE]\n\n")
                await writer.drain()
                return True

            async with self._lock:
                res = self.engine.generate(
                    prompt_ids,
                    max_new_tokens=max_toks,
                    temperature=temp,
                    eos_token_ids=self.tokenizer.eos_token_ids,
                    seed_reference_tokens=seed_ids,
                    allowed_token_ids=allowed_ids,
                )
            self._record_result(res)

            out_text = self.tokenizer.decode(res.output_tokens)
            finish_reason = "length" if len(res.output_tokens) >= max_toks else "stop"
            if is_chat:
                clean_content, reasoning_content, tool_calls = parse_qwen_response(out_text, tools=req_tools)
                msg_obj: dict[str, Any] = {"role": "assistant", "content": clean_content}
                if reasoning_content:
                    msg_obj["reasoning_content"] = reasoning_content
                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls
                    finish_reason = "tool_calls"
                choice = {"index": 0, "message": msg_obj, "finish_reason": finish_reason}
            else:
                choice = {"index": 0, "text": out_text, "finish_reason": finish_reason}
            await self._send_json(
                writer,
                200,
                {
                    "id": req_id,
                    "object": "chat.completion" if is_chat else "text_completion",
                    "created": created,
                    "model": mid,
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(res.output_tokens),
                        "total_tokens": len(prompt_ids) + len(res.output_tokens),
                    },
                    "zeromoe_metrics": {
                        "tok_per_sec": res.tok_per_sec,
                        "prefill_ms": res.prefill_ms,
                        "prefill_matched_tokens": res.prefill_matched_tokens,
                        "mean_tokens_per_verify": res.mean_tokens_per_verify,
                    },
                },
            )
            return True

        await self._send_json(writer, 404, {"error": {"message": f"Unknown endpoint {method} {path}"}})
        return True


async def serve_http(
    engine: CascadedSpecEngine, tokenizer: SlabTokenizer, host: str = "127.0.0.1", port: int = 8000
) -> None:
    srv_app = RawAsyncHttpServer(engine, tokenizer)
    server = await asyncio.start_server(srv_app.handle_client, host, port)
    async with server:
        await server.serve_forever()
