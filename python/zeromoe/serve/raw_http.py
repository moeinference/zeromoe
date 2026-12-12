"""Universal ~150-LOC OpenAI `/v1` HTTP Connector built on `http.server.ThreadingHTTPServer`."""

from __future__ import annotations

import json
import resource
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from zeromoe.kernels import HAS_TORCH
from zeromoe.serve.tokenizer_jinja import MultimodalNotSupportedError, SlabTokenizer, parse_qwen_response
from zeromoe.speculate import CascadedSpecEngine


def _current_rss_gb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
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
    """Resolve effective loaded runtime profile (`L | N | M | S`) from live pool & bit-plane state."""
    pool, manifest = getattr(model, "pool", None), getattr(model, "manifest", None)
    if getattr(model, "is_nested_4bit", False) or getattr(pool, "policy", "") == "nested-4bit":
        return "N"
    hot_cap, warm_cap = int(getattr(pool, "hot_cap", 0)), int(getattr(pool, "warm_cap", 0))
    if hot_cap > 0 and warm_cap == 0 and bool(getattr(model, "is_mode_a", False)):
        return "L"
    if hot_cap == 0 and (
        bool(getattr(manifest, "hi_only", False))
        or not bool(getattr(model, "is_mode_a", True))
        or warm_cap > 0
    ):
        return "S"
    return str(getattr(manifest, "profile", "M") or "M")


def build_engine_status(engine: CascadedSpecEngine, *, server_metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    pool_t, rad_t = engine.model.pool.telemetry, engine.state_cache.telemetry
    vram_alloc, vram_total = _current_vram_gb(engine.model.backend)
    status: dict[str, Any] = {
        "model_id": engine.model.manifest.model_id,
        "model_type": engine.model.manifest.model_type,
        "profile": active_runtime_profile(engine.model),
        "backend": engine.model.backend,
        "execution_mode": "mode_a_whole_graph" if engine.model.is_mode_a else "mode_b_nvme_stream",
        "spec_regime": getattr(getattr(engine, "survival_policy", None), "regime", "default"),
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
        "vram_free_gb": round(max(0.0, vram_total - vram_alloc), 2),
        "max_seq_len": int(getattr(engine.model, "_cg_max_seq_len", 0) or 32768),
    }
    if server_metrics is not None:
        status.update(server_metrics)
    return status


class OpenAIConnectorServer(HTTPServer):
    """Stdlib `HTTPServer` keeping single-thread GPU/CUDA-Graph stream affinity for `ZeroMoE`."""

    def __init__(self, addr: tuple[str, int], engine: CascadedSpecEngine, tokenizer: SlabTokenizer) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.lock = threading.Lock()
        self.started_at = time.monotonic()
        self.stats = {"requests_served": 0, "total_tokens_generated": 0, "tps": 0.0, "ttft": 0.0, "tpv": 1.0}
        super().__init__(addr, _OpenAIHandler)

    def record(self, res: Any) -> None:
        self.stats["requests_served"] += 1
        self.stats["total_tokens_generated"] += len(getattr(res, "output_tokens", ()))
        self.stats["tps"] = float(getattr(res, "tok_per_sec", 0.0))
        self.stats["ttft"] = float(getattr(res, "prefill_ms", 0.0))
        self.stats["tpv"] = float(getattr(res, "mean_tokens_per_verify", 1.0))

    def snapshot(self) -> dict[str, Any]:
        return build_engine_status(
            self.engine,
            server_metrics={
                "uptime_s": round(time.monotonic() - self.started_at, 1),
                "requests_served": int(self.stats["requests_served"]),
                "total_tokens_generated": int(self.stats["total_tokens_generated"]),
                "last_tok_per_sec": round(float(self.stats["tps"]), 2),
                "last_prefill_ms": round(float(self.stats["ttft"]), 1),
                "last_tokens_per_verify": round(float(self.stats["tpv"]), 2),
            },
        )


class _OpenAIHandler(BaseHTTPRequestHandler):
    server: OpenAIConnectorServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _json(self, code: int, payload: dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self._cors()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/v1/metrics"):
            return self._json(200, {"status": "ok", **self.server.snapshot()})
        if path == "/v1/models":
            mid = self.server.engine.model.manifest.model_id
            ctx = int(getattr(self.server.engine.model, "_cg_max_seq_len", 0) or 32768)
            return self._json(200, {"object": "list", "data": [{"id": mid, "object": "model", "context_window": ctx}]})
        self._json(404, {"error": {"message": f"Unknown endpoint GET {path}"}})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/completions", "/v1/chat/completions"):
            return self._json(404, {"error": {"message": f"Unknown endpoint POST {path}"}})
        n_bytes = int(self.headers.get("Content-Length", "0") or 0)
        try:
            req = json.loads(self.rfile.read(n_bytes).decode("utf-8") if n_bytes > 0 else "{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": {"message": "Invalid JSON body"}})

        srv, tok, is_chat = self.server, self.server.tokenizer, (path == "/v1/chat/completions")
        req_tools = req.get("tools") if is_chat else None
        try:
            if is_chat:
                prompt_s = tok.render_chat_prompt(
                    req.get("messages", []),
                    tools=req_tools,
                    add_generation_prompt=bool(req.get("add_generation_prompt", True)),
                    enable_thinking=req.get("enable_thinking"),
                )
                p_ids = tok.encode(prompt_s)
            else:
                raw_p = req.get("prompt", "")
                is_ids = isinstance(raw_p, list) and all(isinstance(x, int) for x in raw_p)
                p_ids = [int(x) for x in raw_p] if is_ids else tok.encode(str(raw_p))
        except MultimodalNotSupportedError as mm_err:
            err_o = {"message": str(mm_err), "type": "invalid_request_error", "code": "multimodal_disabled"}
            return self._json(400, {"error": err_o})

        raw_max = req.get("max_tokens") if req.get("max_tokens") is not None else req.get("max_completion_tokens")
        max_toks, temp = int(raw_max if raw_max is not None else 2048), float(req.get("temperature", 0.0))
        seed_s = req.get("reference_file_text")
        seed_ids = tok.encode(seed_s) if isinstance(seed_s, str) and seed_s else None
        req_id, created, mid = f"zmoe-{uuid.uuid4().hex[:12]}", int(time.time()), srv.engine.model.manifest.model_id

        if req.get("stream", False):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self._cors()
            self.end_headers()

            def _sse(choice_obj: dict[str, Any]) -> None:
                obj_kind = "chat.completion.chunk" if is_chat else "text_completion"
                ev = {"id": req_id, "object": obj_kind, "created": created, "model": mid, "choices": [choice_obj]}
                self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            if is_chat:
                _sse({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None})

            emitted: list[int] = []
            sent, hold_tools = 0, False

            def _on_tok(c_ids: list[int]) -> None:
                nonlocal sent, hold_tools
                emitted.extend(c_ids)
                if hold_tools:
                    return
                full_s = tok.decode(emitted)
                if is_chat:
                    tc_i = full_s.find("<tool_call>")
                    if tc_i != -1:
                        if tc_i > sent:
                            _sse({"index": 0, "delta": {"content": full_s[sent:tc_i]}, "finish_reason": None})
                        sent, hold_tools = tc_i, True
                        return
                    guard = len(full_s)
                    for k in range(min(11, len(full_s) - sent), 0, -1):
                        if "<tool_call>".startswith(full_s[-k:]):
                            guard = len(full_s) - k
                            break
                    if guard > sent:
                        _sse({"index": 0, "delta": {"content": full_s[sent:guard]}, "finish_reason": None})
                        sent = guard
                elif len(full_s) > sent:
                    _sse({"index": 0, "text": full_s[sent:], "finish_reason": None})
                    sent = len(full_s)

            with srv.lock:
                res = srv.engine.generate(
                    p_ids,
                    max_new_tokens=max_toks,
                    temperature=temp,
                    eos_token_ids=tok.eos_token_ids,
                    seed_reference_tokens=seed_ids,
                    allowed_token_ids=req.get("allowed_token_ids"),
                    on_tokens=_on_tok,
                )
            srv.record(res)
            final_s = tok.decode(res.output_tokens)
            fin = "length" if len(res.output_tokens) >= max_toks else "stop"
            if is_chat:
                _, _, tcs = parse_qwen_response(final_s, tools=req_tools)
                if tcs:
                    fin = "tool_calls"
                    for idx, tc in enumerate(tcs):
                        tc_d = [{"index": idx, "id": tc["id"], "type": "function", "function": tc["function"]}]
                        _sse({"index": 0, "delta": {"tool_calls": tc_d}, "finish_reason": None})
                elif not hold_tools and len(final_s) > sent:
                    _sse({"index": 0, "delta": {"content": final_s[sent:]}, "finish_reason": None})
                _sse({"index": 0, "delta": {}, "finish_reason": fin})
            else:
                _sse({"index": 0, "text": "", "finish_reason": fin})
            if isinstance(req.get("stream_options"), dict) and req["stream_options"].get("include_usage"):
                u = {
                    "prompt_tokens": len(p_ids),
                    "completion_tokens": len(res.output_tokens),
                    "total_tokens": len(p_ids) + len(res.output_tokens),
                }
                u_ev = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": mid,
                    "choices": [],
                    "usage": u,
                }
                self.wfile.write(f"data: {json.dumps(u_ev)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        with srv.lock:
            res = srv.engine.generate(
                p_ids,
                max_new_tokens=max_toks,
                temperature=temp,
                eos_token_ids=tok.eos_token_ids,
                seed_reference_tokens=seed_ids,
                allowed_token_ids=req.get("allowed_token_ids"),
            )
        srv.record(res)
        out_s = tok.decode(res.output_tokens)
        fin = "length" if len(res.output_tokens) >= max_toks else "stop"
        if is_chat:
            clean_c, reas_c, tcs = parse_qwen_response(out_s, tools=req_tools)
            msg_o: dict[str, Any] = {"role": "assistant", "content": clean_c}
            if reas_c:
                msg_o["reasoning_content"] = reas_c
            if tcs:
                msg_o["tool_calls"], fin = tcs, "tool_calls"
            choice = {"index": 0, "message": msg_o, "finish_reason": fin}
        else:
            choice = {"index": 0, "text": out_s, "finish_reason": fin}
        self._json(
            200,
            {
                "id": req_id,
                "object": "chat.completion" if is_chat else "text_completion",
                "created": created,
                "model": mid,
                "choices": [choice],
                "usage": {
                    "prompt_tokens": len(p_ids),
                    "completion_tokens": len(res.output_tokens),
                    "total_tokens": len(p_ids) + len(res.output_tokens),
                },
                "zeromoe_metrics": {
                    "tok_per_sec": res.tok_per_sec,
                    "prefill_ms": res.prefill_ms,
                    "prefill_matched_tokens": res.prefill_matched_tokens,
                    "mean_tokens_per_verify": res.mean_tokens_per_verify,
                },
            },
        )


RawAsyncHttpServer = OpenAIConnectorServer


async def serve_http(
    engine: CascadedSpecEngine, tokenizer: SlabTokenizer, host: str = "127.0.0.1", port: int = 8000
) -> None:
    httpd = OpenAIConnectorServer((host, port), engine, tokenizer)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
