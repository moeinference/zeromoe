"""Zero-Dependency `MCP stdio` JSON-RPC 2.0 Server for Coding Agents (`Claude Code`, `OpenCode`, `Codex`)."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from zeromoe.serve.raw_http import build_engine_status
from zeromoe.serve.tokenizer_jinja import SlabTokenizer
from zeromoe.speculate import CascadedSpecEngine

MCP_TOOLS_SCHEMA = [
    {
        "name": "zeromoe_complete",
        "description": "Fast local MoE completion with Hybrid Radix+DeltaNet prefix caching.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "max_tokens": {"type": "integer", "default": 256},
                "temperature": {"type": "number", "default": 0.0},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "zeromoe_edit_file_fast",
        "description": (
            "Pre-seeds ZeroMoE's Rust SuffixAutomaton with original_code for 200+ tok/s speculative code refactoring."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {"type": "string"},
                "original_code": {"type": "string"},
                "max_tokens": {"type": "integer", "default": 512},
            },
            "required": ["instruction", "original_code"],
        },
    },
    {
        "name": "zeromoe_status",
        "description": "Inspect live Tier 0/1/2 expert cache hit rates, NVMe bytes read, and Radix prefix telemetry.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_mcp_jsonrpc_message(
    msg: dict[str, Any],
    engine: CascadedSpecEngine,
    tokenizer: SlabTokenizer,
) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP request; returns `None` for notifications."""
    method = msg.get("method", "")
    req_id = msg.get("id")
    if req_id is None or method.startswith("notifications/"):
        return None

    if method == "initialize":
        from zeromoe import __version__

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "zeromoe-mcp", "version": __version__},
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS_SCHEMA}}

    if method == "tools/call":
        params = msg.get("params", {})
        tname = params.get("name")
        args = params.get("arguments", {})

        if tname == "zeromoe_status":
            text = json.dumps(build_engine_status(engine), indent=2)
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}

        if tname == "zeromoe_complete":
            p_ids = tokenizer.encode(str(args.get("prompt", "")))
            res = engine.generate(
                p_ids,
                max_new_tokens=int(args.get("max_tokens", 256)),
                temperature=float(args.get("temperature", 0.0)),
                eos_token_ids=tokenizer.eos_token_ids,
            )
            out = tokenizer.decode(res.output_tokens)
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": out}]}}

        if tname == "zeromoe_edit_file_fast":
            orig = str(args.get("original_code", ""))
            instr = str(args.get("instruction", ""))
            prompt_str = tokenizer.render_chat_prompt([{"role": "user", "content": f"{instr}\n\n```\n{orig}\n```"}])
            p_ids = tokenizer.encode(prompt_str)
            seed_ids = tokenizer.encode(orig)
            res = engine.generate(
                p_ids,
                max_new_tokens=int(args.get("max_tokens", 512)),
                temperature=0.0,
                eos_token_ids=tokenizer.eos_token_ids,
                seed_reference_tokens=seed_ids,
            )
            out = tokenizer.decode(res.output_tokens)
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": out}]}}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown tool {tname!r}"},
        }

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method {method!r}"}}


def run_mcp_stdio_loop(
    engine: CascadedSpecEngine,
    tokenizer: SlabTokenizer,
    *,
    in_stream: TextIO = sys.stdin,
    out_stream: TextIO = sys.stdout,
) -> None:
    for line in in_stream:
        line_s = line.strip()
        if not line_s:
            continue
        msg = json.loads(line_s)
        resp = handle_mcp_jsonrpc_message(msg, engine, tokenizer)
        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()
