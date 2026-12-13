"""Universal Zero-Dependency OpenAI `/v1` + Anthropic `/v1/messages` HTTP Connector."""

from __future__ import annotations

import contextlib
import json
import resource
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from zeromoe.kernels import HAS_TORCH
from zeromoe.serve.tokenizer_jinja import (
    FORBIDDEN_CONTENT_TYPES,
    MultimodalNotSupportedError,
    SlabTokenizer,
    parse_qwen_response,
)
from zeromoe.speculate import CascadedSpecEngine
from zeromoe.speculate.json_pda_mask import JsonPdaDraftMasker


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


def _backend_stream_ctx(engine: Any) -> Any:
    if getattr(getattr(engine, "model", None), "backend", "") == "mlx":
        try:
            import mlx.core as mx

            return mx.stream(mx.default_stream(mx.default_device()))
        except Exception:
            return contextlib.nullcontext()
    return contextlib.nullcontext()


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


def _check_block_not_multimodal(blk: dict[str, Any]) -> None:
    btype = str(blk.get("type", "")).lower()
    if btype in FORBIDDEN_CONTENT_TYPES or "image_url" in blk:
        raise MultimodalNotSupportedError(
            f"ZeroMoE is strictly text/code-only; unsupported multimodal content block {btype!r}"
        )


def _normalize_anthropic_tools(raw_tools: Any) -> list[dict[str, Any]] | None:
    if not isinstance(raw_tools, list) or not raw_tools:
        return None
    out: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if "function" in t and isinstance(t["function"], dict):
            out.append(t)
            continue
        name = str(t.get("name", "")).strip()
        if not name:
            continue
        schema = t.get("input_schema") or t.get("parameters") or {"type": "object", "properties": {}}
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(t.get("description", "")),
                    "parameters": schema,
                },
            }
        )
    return out or None


def _extract_tool_result_text(raw_content: Any) -> str:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                _check_block_not_multimodal(item)
                if item.get("type") == "text" or "text" in item:
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
        return "".join(parts)
    return json.dumps(raw_content, ensure_ascii=False)


def render_anthropic_messages_prompt(
    tok: SlabTokenizer,
    req: dict[str, Any],
) -> tuple[str, list[dict[str, Any]] | None]:
    """Convert an Anthropic `/v1/messages` payload into rendered model prompt + normalized tool schemas."""
    oai_tools = _normalize_anthropic_tools(req.get("tools"))
    oai_msgs: list[dict[str, Any]] = []

    raw_sys = req.get("system")
    sys_parts: list[str] = []
    if isinstance(raw_sys, str) and raw_sys.strip():
        sys_parts.append(raw_sys)
    elif isinstance(raw_sys, list):
        for blk in raw_sys:
            if isinstance(blk, str) and blk:
                sys_parts.append(blk)
            elif isinstance(blk, dict):
                _check_block_not_multimodal(blk)
                if blk.get("type") == "text" or "text" in blk:
                    txt = str(blk.get("text", ""))
                    if txt:
                        sys_parts.append(txt)

    use_fallback_xml = getattr(tok, "_chat_template", None) is None
    if use_fallback_xml and oai_tools:
        tools_xml = "\n".join(json.dumps(t, ensure_ascii=False) for t in oai_tools)
        sys_parts.append(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{tools_xml}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n"
            '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
        )

    if sys_parts:
        oai_msgs.append({"role": "system", "content": "\n\n".join(sys_parts)})

    for msg in req.get("messages", []) or ():
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, str):
            oai_msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            oai_msgs.append({"role": role, "content": str(content or "")})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            think_parts: list[str] = []
            tcs: list[dict[str, Any]] = []
            fallback_tc_xml: list[str] = []
            for blk in content:
                if isinstance(blk, str):
                    text_parts.append(blk)
                    continue
                if not isinstance(blk, dict):
                    continue
                _check_block_not_multimodal(blk)
                btype = str(blk.get("type", "")).lower()
                if btype == "thinking":
                    think_parts.append(str(blk.get("thinking", "")))
                elif btype == "tool_use":
                    tc_id = str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:12]}")
                    tc_name = str(blk.get("name", ""))
                    tc_in = blk.get("input", {})
                    args_obj = tc_in if isinstance(tc_in, dict) else {}
                    if isinstance(tc_in, str):
                        try:
                            parsed_in = json.loads(tc_in)
                            args_obj = parsed_in if isinstance(parsed_in, dict) else {"value": parsed_in}
                        except ValueError:
                            args_obj = {}
                    args_s = json.dumps(args_obj, ensure_ascii=False)
                    tcs.append({"id": tc_id, "type": "function", "function": {"name": tc_name, "arguments": args_s}})
                    if use_fallback_xml:
                        tc_json = json.dumps({"name": tc_name, "arguments": args_obj}, ensure_ascii=False)
                        fallback_tc_xml.append(f"<tool_call>\n{tc_json}\n</tool_call>")
                elif btype == "text" or "text" in blk:
                    text_parts.append(str(blk.get("text", "")))
            body_text = "".join(text_parts)
            if use_fallback_xml and fallback_tc_xml:
                body_text = (body_text + "\n" + "\n".join(fallback_tc_xml)).strip()
            a_msg: dict[str, Any] = {"role": "assistant", "content": body_text}
            if think_parts:
                a_msg["reasoning_content"] = "\n\n".join(think_parts)
            if tcs:
                a_msg["tool_calls"] = tcs
            oai_msgs.append(a_msg)
        else:
            user_texts: list[str] = []
            emitted_tool = False
            for blk in content:
                if isinstance(blk, str):
                    user_texts.append(blk)
                    continue
                if not isinstance(blk, dict):
                    continue
                _check_block_not_multimodal(blk)
                btype = str(blk.get("type", "")).lower()
                if btype == "tool_result":
                    tr_txt = _extract_tool_result_text(blk.get("content"))
                    if blk.get("is_error"):
                        tr_txt = f"[Tool Error]\n{tr_txt}"
                    if use_fallback_xml:
                        oai_msgs.append({"role": "user", "content": f"<tool_response>\n{tr_txt}\n</tool_response>"})
                    else:
                        oai_msgs.append(
                            {"role": "tool", "tool_call_id": str(blk.get("tool_use_id", "")), "content": tr_txt}
                        )
                    emitted_tool = True
                elif btype == "text" or "text" in blk:
                    user_texts.append(str(blk.get("text", "")))
            joined_u = "".join(user_texts)
            if joined_u or not emitted_tool:
                oai_msgs.append({"role": "user", "content": joined_u})

    thinking_cfg = req.get("thinking")
    enable_thinking: bool | None = None
    if isinstance(thinking_cfg, dict):
        enable_thinking = thinking_cfg.get("type") == "enabled"
    elif "enable_thinking" in req:
        enable_thinking = req.get("enable_thinking")

    prompt_s = tok.render_chat_prompt(
        oai_msgs,
        tools=oai_tools,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return prompt_s, oai_tools


def _find_earliest_stop(text: str, stop_seqs: list[str]) -> tuple[int, str | None]:
    best_pos = -1
    best_seq: str | None = None
    for seq in stop_seqs:
        p = text.find(seq)
        if p != -1 and (best_pos == -1 or p < best_pos or (p == best_pos and len(seq) > len(best_seq or ""))):
            best_pos = p
            best_seq = seq
    return best_pos, best_seq


def _safe_emit_end(text: str, sent: int, markers: tuple[str, ...]) -> int:
    guard = len(text)
    avail = guard - sent
    if avail <= 0:
        return guard
    for m in markers:
        max_k = min(len(m) - 1, avail)
        for k in range(max_k, 0, -1):
            if m.startswith(text[-k:]):
                guard = min(guard, len(text) - k)
                break
    return guard


class OpenAIConnectorServer(HTTPServer):
    """Stdlib `HTTPServer` keeping single-thread GPU/CUDA-Graph stream affinity for `ZeroMoE`."""

    def __init__(self, addr: tuple[str, int], engine: CascadedSpecEngine, tokenizer: SlabTokenizer) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.lock = threading.Lock()
        self.started_at = time.monotonic()
        self.stats = {"requests_served": 0, "total_tokens_generated": 0, "tps": 0.0, "ttft": 0.0, "tpv": 1.0}
        self._json_pda_masker: JsonPdaDraftMasker | None = None
        super().__init__(addr, _OpenAIHandler)

    def get_json_pda_masker(self) -> JsonPdaDraftMasker | None:
        if self._json_pda_masker is None and self.tokenizer is not None:
            v_sz = int(getattr(self.tokenizer, "vocab_size", 0) or 0)
            if v_sz > 0:
                vocab = [self.tokenizer.decode([i]) for i in range(v_sz)]
                self._json_pda_masker = JsonPdaDraftMasker(
                    vocab,
                    eos_token_ids=self.tokenizer.eos_token_ids,
                    require_root_object=True,
                )
        return self._json_pda_masker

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
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta",
        )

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

    def _handle_anthropic_messages(self, path: str, req: dict[str, Any]) -> None:
        srv, tok = self.server, self.server.tokenizer
        try:
            prompt_s, oai_tools = render_anthropic_messages_prompt(tok, req)
            p_ids = tok.encode(prompt_s)
        except MultimodalNotSupportedError as mm_err:
            return self._json(
                400,
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "multimodal_disabled",
                        "message": str(mm_err),
                    },
                },
            )

        if path == "/v1/messages/count_tokens":
            return self._json(200, {"input_tokens": len(p_ids)})

        raw_max = req.get("max_tokens")
        max_toks = int(raw_max if raw_max is not None else 2048)
        if max_toks <= 0:
            return self._json(
                400,
                {"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens must be > 0"}},
            )
        temp = float(req.get("temperature", 0.0))
        stop_seqs = [str(s) for s in (req.get("stop_sequences") or ()) if isinstance(s, str) and s]
        stop_check = (lambda gen_ids: any(s in tok.decode(gen_ids) for s in stop_seqs)) if stop_seqs else None

        msg_id = f"msg_{uuid.uuid4().hex[:20]}"
        resp_model = str(req.get("model") or srv.engine.model.manifest.model_id)

        if req.get("stream", False):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self._cors()
            self.end_headers()

            def _anth_sse(event_name: str, payload: dict[str, Any]) -> None:
                raw_ev = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
                self.wfile.write(raw_ev)
                self.wfile.flush()

            _anth_sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": resp_model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": len(p_ids), "output_tokens": 0},
                    },
                },
            )

            emitted: list[int] = []
            sent = 0
            next_block_idx = 0
            open_text_idx: int | None = None
            hold_structured = False
            thinking_emitted = False
            guard_markers = ("<tool_call>", "<think>", *stop_seqs)

            def _emit_text_delta(chunk: str) -> None:
                nonlocal next_block_idx, open_text_idx
                if not chunk:
                    return
                if open_text_idx is None:
                    open_text_idx = next_block_idx
                    next_block_idx += 1
                    _anth_sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": open_text_idx,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                _anth_sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": open_text_idx,
                        "delta": {"type": "text_delta", "text": chunk},
                    },
                )

            def _close_open_text() -> None:
                nonlocal open_text_idx
                if open_text_idx is not None:
                    _anth_sse("content_block_stop", {"type": "content_block_stop", "index": open_text_idx})
                    open_text_idx = None

            def _on_tok(c_ids: list[int]) -> None:
                nonlocal sent, hold_structured, thinking_emitted, next_block_idx
                emitted.extend(c_ids)
                if hold_structured:
                    if not thinking_emitted:
                        full_think = tok.decode(emitted)
                        end_th = full_think.find("</think>")
                        if end_th != -1:
                            th_start = full_think.find("<think>")
                            inner_th = (
                                full_think[th_start + len("<think>") : end_th].strip()
                                if th_start != -1
                                else full_think[:end_th].strip()
                            )
                            if inner_th:
                                th_idx = next_block_idx
                                next_block_idx += 1
                                _anth_sse(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": th_idx,
                                        "content_block": {"type": "thinking", "thinking": ""},
                                    },
                                )
                                _anth_sse(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": th_idx,
                                        "delta": {"type": "thinking_delta", "thinking": inner_th},
                                    },
                                )
                                _anth_sse("content_block_stop", {"type": "content_block_stop", "index": th_idx})
                            thinking_emitted = True
                            after_idx = end_th + len("</think>")
                            while after_idx < len(full_think) and full_think[after_idx] in "\r\n":
                                after_idx += 1
                            sent = after_idx
                            hold_structured = False
                        else:
                            return
                    else:
                        return

                full_s = tok.decode(emitted)
                if sent == 0 and not thinking_emitted:
                    lstripped = full_s.lstrip()
                    if lstripped.startswith("<think>"):
                        hold_structured = True
                        return
                    if lstripped and "<think>".startswith(lstripped):
                        return

                tc_i = full_s.find("<tool_call>", sent)
                stop_i, _ = _find_earliest_stop(full_s[sent:], stop_seqs) if stop_seqs else (-1, None)
                abs_stop_i = (sent + stop_i) if stop_i != -1 else -1

                cuts = [pos for pos in (tc_i, abs_stop_i) if pos != -1]
                if cuts:
                    cut = min(cuts)
                    if cut > sent:
                        _emit_text_delta(full_s[sent:cut])
                    sent = cut
                    hold_structured = True
                    return

                guard = _safe_emit_end(full_s, sent, guard_markers)
                if guard > sent:
                    _emit_text_delta(full_s[sent:guard])
                    sent = guard

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_toks,
                "temperature": temp,
                "eos_token_ids": tok.eos_token_ids,
                "on_tokens": _on_tok,
            }
            if stop_check is not None:
                gen_kwargs["stop_check"] = stop_check

            with srv.lock, _backend_stream_ctx(srv.engine):
                res = srv.engine.generate(p_ids, **gen_kwargs)
            srv.record(res)

            raw_final = tok.decode(res.output_tokens)
            stop_pos, matched_stop = _find_earliest_stop(raw_final, stop_seqs) if stop_seqs else (-1, None)
            tc_first = raw_final.find("<tool_call>")
            if stop_pos != -1 and (tc_first == -1 or stop_pos < tc_first):
                raw_final = raw_final[:stop_pos]
            else:
                matched_stop = None

            clean_c, reas_c, tcs = parse_qwen_response(raw_final, tools=oai_tools)
            if reas_c and not thinking_emitted:
                _close_open_text()
                th_idx = next_block_idx
                next_block_idx += 1
                _anth_sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": th_idx,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                )
                _anth_sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": th_idx,
                        "delta": {"type": "thinking_delta", "thinking": reas_c},
                    },
                )
                _anth_sse("content_block_stop", {"type": "content_block_stop", "index": th_idx})
                thinking_emitted = True

            if sent == 0 and clean_c:
                _emit_text_delta(clean_c)
            elif not tcs and (sent > 0 or not reas_c) and len(raw_final) > sent:
                _emit_text_delta(raw_final[sent:])
            elif not tcs and open_text_idx is None and not thinking_emitted:
                open_text_idx = next_block_idx
                next_block_idx += 1
                _anth_sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": open_text_idx,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            _close_open_text()

            for tc in tcs:
                tb_idx = next_block_idx
                next_block_idx += 1
                tool_id = f"toolu_{uuid.uuid4().hex[:12]}"
                fn_name = tc["function"]["name"]
                args_json = tc["function"]["arguments"]
                _anth_sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": tb_idx,
                        "content_block": {"type": "tool_use", "id": tool_id, "name": fn_name, "input": {}},
                    },
                )
                _anth_sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": tb_idx,
                        "delta": {"type": "input_json_delta", "partial_json": args_json},
                    },
                )
                _anth_sse("content_block_stop", {"type": "content_block_stop", "index": tb_idx})

            hit_eos = bool(res.output_tokens and res.output_tokens[-1] in tok.eos_token_ids)
            if tcs:
                stop_reason, stop_seq_out = "tool_use", None
            elif matched_stop is not None:
                stop_reason, stop_seq_out = "stop_sequence", matched_stop
            elif len(res.output_tokens) >= max_toks and not hit_eos:
                stop_reason, stop_seq_out = "max_tokens", None
            else:
                stop_reason, stop_seq_out = "end_turn", None

            _anth_sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq_out},
                    "usage": {"input_tokens": len(p_ids), "output_tokens": len(res.output_tokens)},
                },
            )
            _anth_sse("message_stop", {"type": "message_stop"})
            return

        gen_kwargs = {
            "max_new_tokens": max_toks,
            "temperature": temp,
            "eos_token_ids": tok.eos_token_ids,
        }
        if stop_check is not None:
            gen_kwargs["stop_check"] = stop_check
        with srv.lock, _backend_stream_ctx(srv.engine):
            res = srv.engine.generate(p_ids, **gen_kwargs)
        srv.record(res)

        raw_out = tok.decode(res.output_tokens)
        stop_pos, matched_stop = _find_earliest_stop(raw_out, stop_seqs) if stop_seqs else (-1, None)
        tc_first = raw_out.find("<tool_call>")
        if stop_pos != -1 and (tc_first == -1 or stop_pos < tc_first):
            raw_out = raw_out[:stop_pos]
        else:
            matched_stop = None

        clean_c, reas_c, tcs = parse_qwen_response(raw_out, tools=oai_tools)
        blocks: list[dict[str, Any]] = []
        if reas_c:
            blocks.append({"type": "thinking", "thinking": reas_c})
        if clean_c or (not tcs and not reas_c):
            blocks.append({"type": "text", "text": clean_c or ""})
        for tc in tcs:
            try:
                parsed_input = json.loads(tc["function"]["arguments"])
                if not isinstance(parsed_input, dict):
                    parsed_input = {"value": parsed_input}
            except ValueError:
                parsed_input = {}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": f"toolu_{uuid.uuid4().hex[:12]}",
                    "name": tc["function"]["name"],
                    "input": parsed_input,
                }
            )

        hit_eos = bool(res.output_tokens and res.output_tokens[-1] in tok.eos_token_ids)
        if tcs:
            stop_reason, stop_seq_out = "tool_use", None
        elif matched_stop is not None:
            stop_reason, stop_seq_out = "stop_sequence", matched_stop
        elif len(res.output_tokens) >= max_toks and not hit_eos:
            stop_reason, stop_seq_out = "max_tokens", None
        else:
            stop_reason, stop_seq_out = "end_turn", None

        self._json(
            200,
            {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": resp_model,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": stop_seq_out,
                "usage": {
                    "input_tokens": len(p_ids),
                    "output_tokens": len(res.output_tokens),
                },
            },
        )

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        valid_paths = (
            "/v1/completions",
            "/v1/chat/completions",
            "/v1/messages",
            "/v1/messages/count_tokens",
        )
        if path not in valid_paths:
            return self._json(404, {"error": {"message": f"Unknown endpoint POST {path}"}})
        n_bytes = int(self.headers.get("Content-Length", "0") or 0)
        try:
            req = json.loads(self.rfile.read(n_bytes).decode("utf-8") if n_bytes > 0 else "{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": {"message": "Invalid JSON body"}})

        if path in ("/v1/messages", "/v1/messages/count_tokens"):
            return self._handle_anthropic_messages(path, req)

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
        resp_fmt = req.get("response_format")
        use_json_pda = isinstance(resp_fmt, dict) and resp_fmt.get("type") in ("json_object", "json_schema")
        pda_masker = srv.get_json_pda_masker() if use_json_pda else None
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

            oai_stream_kw: dict[str, Any] = {
                "max_new_tokens": max_toks,
                "temperature": temp,
                "eos_token_ids": tok.eos_token_ids,
                "seed_reference_tokens": seed_ids,
                "allowed_token_ids": req.get("allowed_token_ids"),
                "on_tokens": _on_tok,
            }
            if pda_masker is not None:
                oai_stream_kw["json_pda_masker"] = pda_masker
            with srv.lock, _backend_stream_ctx(srv.engine):
                res = srv.engine.generate(p_ids, **oai_stream_kw)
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

        oai_kw: dict[str, Any] = {
            "max_new_tokens": max_toks,
            "temperature": temp,
            "eos_token_ids": tok.eos_token_ids,
            "seed_reference_tokens": seed_ids,
            "allowed_token_ids": req.get("allowed_token_ids"),
        }
        if pda_masker is not None:
            oai_kw["json_pda_masker"] = pda_masker
        with srv.lock, _backend_stream_ctx(srv.engine):
            res = srv.engine.generate(p_ids, **oai_kw)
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
