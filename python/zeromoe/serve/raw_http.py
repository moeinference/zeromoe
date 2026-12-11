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
from zeromoe.serve.tokenizer_jinja import MultimodalNotSupportedError, SlabTokenizer
from zeromoe.speculate.cascade_engine import CascadedSpecEngine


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
        "profile": engine.model.manifest.profile,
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

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]) -> None:
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 500: "Internal Server Error"}.get(status, "Error")
        body = (json.dumps(payload) + "\n").encode("utf-8")
        hdr = (
            f"HTTP/1.1 {status} {reason}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(hdr + body)
        await writer.drain()

    async def _dispatch(self, method: str, path: str, raw_body: bytes, writer: asyncio.StreamWriter) -> bool:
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
            try:
                if is_chat:
                    prompt_str = self.tokenizer.render_chat_prompt(
                        req.get("messages", []),
                        tools=req.get("tools"),
                        add_generation_prompt=bool(req.get("add_generation_prompt", True)),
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

            max_toks = int(req.get("max_tokens", 256))
            temp = float(req.get("temperature", 0.0))
            allowed_ids = req.get("allowed_token_ids")
            seed_text = req.get("reference_file_text")
            seed_ids = self.tokenizer.encode(seed_text) if isinstance(seed_text, str) and seed_text else None
            req_id = f"zmoe-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            mid = self.engine.model.manifest.model_id

            if req.get("stream", False):
                hdr = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
                )
                writer.write(hdr)
                await writer.drain()

                def _emit_live_chunk(c_ids: list[int]) -> None:
                    piece = self.tokenizer.decode(c_ids)
                    choice = (
                        {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                        if is_chat
                        else {"index": 0, "text": piece, "finish_reason": None}
                    )
                    ev = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": mid,
                        "choices": [choice],
                    }
                    writer.write(f"data: {json.dumps(ev)}\n\n".encode())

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
                stream_opts = req.get("stream_options") or {}
                if isinstance(stream_opts, dict) and stream_opts.get("include_usage"):
                    u_ev = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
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
            choice = (
                {"index": 0, "message": {"role": "assistant", "content": out_text}, "finish_reason": "stop"}
                if is_chat
                else {"index": 0, "text": out_text, "finish_reason": "stop"}
            )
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
