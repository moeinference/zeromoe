"""Tokenizer, Jinja2 `chat_template` renderer, and OpenAI `<tool_call>` wire adapter for coding agents."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment


class MultimodalNotSupportedError(ValueError):
    """Raised (`HTTP 400`) when a request contains image, video, or audio content blocks."""


FORBIDDEN_CONTENT_TYPES = {"image", "image_url", "input_image", "audio", "input_audio", "video", "video_url"}

_SPECIAL_STOP_STRINGS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>")
_TURN_BOUNDARY_STOP = "<|im_start|>"
_THINK_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)


def _strip_single_outer_newline(val: str) -> str:
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    return val


def _build_tool_param_types(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    schema_map: dict[str, dict[str, Any]] = {}
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function", tool)
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        props = (fn.get("parameters") or {}).get("properties") if isinstance(fn.get("parameters"), dict) else None
        if isinstance(name, str) and isinstance(props, dict):
            schema_map[name] = props
    return schema_map


def _coerce_param_value(raw_val: str, prop_schema: dict[str, Any] | None) -> Any:
    val = _strip_single_outer_newline(raw_val)
    if not isinstance(prop_schema, dict):
        return val
    ptype = prop_schema.get("type")
    types = {ptype} if isinstance(ptype, str) else (set(ptype) if isinstance(ptype, list) else set())
    stripped = val.strip()
    if "boolean" in types and stripped.lower() in ("true", "false"):
        return stripped.lower() == "true"
    if "integer" in types:
        try:
            return int(stripped)
        except ValueError:
            pass
    if "number" in types:
        try:
            return float(stripped)
        except ValueError:
            pass
    if ("object" in types or "array" in types) or (types and "string" not in types):
        try:
            return json.loads(stripped)
        except ValueError:
            pass
    return val


def parse_qwen_response(
    raw_text: str,
    *,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    """Extract `(content, reasoning_content, openai_tool_calls)` from Qwen3/Qwen3.6 model output."""
    text = raw_text
    if _TURN_BOUNDARY_STOP in text:
        text = text.split(_TURN_BOUNDARY_STOP, 1)[0]
    for tok_s in _SPECIAL_STOP_STRINGS:
        text = text.replace(tok_s, "")

    reasoning_parts: list[str] = []

    def _collect_think(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            reasoning_parts.append(inner)
        return ""

    text = _THINK_RE.sub(_collect_think, text)
    # Handle prompt-prefilled `<think>\n...\n</think>` where opening `<think>` was in the prompt
    if "</think>" in text:
        before_t, after_t = text.split("</think>", 1)
        if before_t.strip():
            reasoning_parts.insert(0, before_t.strip())
        text = after_t.lstrip("\r\n")

    tool_calls: list[dict[str, Any]] = []
    param_schemas = _build_tool_param_types(tools)

    if "<tool_call>" in text:
        for match in _TOOL_CALL_RE.finditer(text):
            body = match.group(1).strip()
            if not body:
                continue
            fn_match = _FUNC_RE.search(body)
            if fn_match is not None:
                fn_name = fn_match.group(1).strip()
                fn_body = fn_match.group(2)
                props = param_schemas.get(fn_name, {})
                args_dict: dict[str, Any] = {}
                for pm in _PARAM_RE.finditer(fn_body):
                    pname = pm.group(1).strip()
                    args_dict[pname] = _coerce_param_value(pm.group(2), props.get(pname))
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
                    }
                )
            else:
                try:
                    parsed = json.loads(body)
                    if isinstance(parsed, dict) and "name" in parsed:
                        fn_name = str(parsed["name"])
                        raw_args = parsed.get("arguments", {})
                        args_json = (
                            raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                        )
                        tool_calls.append(
                            {
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {"name": fn_name, "arguments": args_json},
                            }
                        )
                except ValueError:
                    continue
        if tool_calls:
            text = text.split("<tool_call>", 1)[0]

    clean_content: str | None = text.strip() if tool_calls else text
    if tool_calls and not clean_content:
        clean_content = None
    reasoning_out = "\n\n".join(reasoning_parts) if reasoning_parts else None
    return clean_content, reasoning_out, tool_calls


def strip_special_tokens(text: str) -> str:
    out = text.split(_TURN_BOUNDARY_STOP, 1)[0] if _TURN_BOUNDARY_STOP in text else text
    for tok_s in _SPECIAL_STOP_STRINGS:
        out = out.replace(tok_s, "")
    return out


def validate_and_normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reject multimodal blocks, normalize `developer`/mid-turn `system` roles, and unpack JSON `tool_calls`."""
    flat: list[dict[str, Any]] = []
    for msg in messages:
        new_msg = dict(msg)
        role = str(new_msg.get("role", "user"))
        if role == "developer":
            role = "system"
            new_msg["role"] = "system"

        content = new_msg.get("content")
        if content is None:
            new_msg["content"] = ""
        elif isinstance(content, list):
            parts: list[str] = []
            for blk in content:
                if isinstance(blk, dict):
                    btype = str(blk.get("type", "")).lower()
                    if btype in FORBIDDEN_CONTENT_TYPES or "image_url" in blk:
                        raise MultimodalNotSupportedError(
                            f"ZeroMoE is strictly text/code-only; unsupported multimodal content block {btype!r}"
                        )
                    if btype == "text" or "text" in blk:
                        parts.append(str(blk.get("text", "")))
                elif isinstance(blk, str):
                    parts.append(blk)
            new_msg["content"] = "".join(parts)

        tcs = new_msg.get("tool_calls")
        if isinstance(tcs, list):
            norm_tcs: list[dict[str, Any]] = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                tc_copy = dict(tc)
                if isinstance(tc_copy.get("function"), dict):
                    fn_copy = dict(tc_copy["function"])
                    raw_a = fn_copy.get("arguments", {})
                    if isinstance(raw_a, str):
                        try:
                            parsed_a = json.loads(raw_a)
                            fn_copy["arguments"] = parsed_a if isinstance(parsed_a, dict) else {"value": parsed_a}
                        except ValueError:
                            fn_copy["arguments"] = {}
                    elif raw_a is None:
                        fn_copy["arguments"] = {}
                    tc_copy["function"] = fn_copy
                elif isinstance(tc_copy.get("arguments"), str):
                    try:
                        parsed_a = json.loads(tc_copy["arguments"])
                        tc_copy["arguments"] = parsed_a if isinstance(parsed_a, dict) else {"value": parsed_a}
                    except ValueError:
                        tc_copy["arguments"] = {}
                norm_tcs.append(tc_copy)
            new_msg["tool_calls"] = norm_tcs
        flat.append(new_msg)

    # Consolidate system messages so Qwen3.6's strict `System message must be at the beginning` invariant holds
    sys_parts: list[str] = []
    rest: list[dict[str, Any]] = []
    idx = 0
    while idx < len(flat) and flat[idx].get("role") == "system":
        c_str = str(flat[idx].get("content", "")).strip()
        if c_str:
            sys_parts.append(c_str)
        idx += 1
    for m in flat[idx:]:
        if m.get("role") == "system":
            c_str = str(m.get("content", "")).strip()
            if c_str:
                rest.append({"role": "user", "content": f"[System Note]\n{c_str}"})
        else:
            rest.append(m)
    out: list[dict[str, Any]] = []
    if sys_parts:
        out.append({"role": "system", "content": "\n\n".join(sys_parts)})
    out.extend(rest)
    return out


class SlabTokenizer:
    """Thin wrapper over `tokenizers.Tokenizer` + official Jinja2 `chat_template`."""

    def __init__(self, slab_dir: str | Path, vocab_size: int = 128) -> None:
        sdir = Path(slab_dir)
        self.vocab_size = int(vocab_size)
        self.eos_token_ids: set[int] = set()
        self._tok: Any = None
        self._chat_template: str | None = None

        tok_path = sdir / "tokenizer.json"
        if tok_path.exists():
            from tokenizers import Tokenizer

            self._tok = Tokenizer.from_file(str(tok_path))

        jinja_path = sdir / "chat_template.jinja"
        if jinja_path.exists():
            self._chat_template = jinja_path.read_text(encoding="utf-8")

        tcfg_path = sdir / "tokenizer_config.json"
        if tcfg_path.exists():
            tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
            if self._chat_template is None and isinstance(tcfg.get("chat_template"), str):
                self._chat_template = tcfg["chat_template"]

        for cfg_name in ("config.json", "generation_config.json"):
            cfg_path = sdir / cfg_name
            if cfg_path.exists():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                t_cfg = cfg.get("text_config", cfg)
                eos = t_cfg.get("eos_token_id")
                if isinstance(eos, int):
                    self.eos_token_ids.add(eos)
                elif isinstance(eos, list):
                    self.eos_token_ids.update(int(x) for x in eos if isinstance(x, int))

        if self._tok is not None:
            for stop_s in (*_SPECIAL_STOP_STRINGS, _TURN_BOUNDARY_STOP):
                tid = self._tok.token_to_id(stop_s)
                if isinstance(tid, int) and tid >= 0:
                    self.eos_token_ids.add(tid)

    def encode(self, text: str) -> list[int]:
        if self._tok is not None:
            return [int(x) for x in self._tok.encode(text).ids]
        raw = [int(b) % max(1, self.vocab_size) for b in text.encode("utf-8")]
        return raw if raw else [0]

    def decode(self, token_ids: list[int]) -> str:
        if self._tok is not None:
            raw_s = str(self._tok.decode([int(t) for t in token_ids], skip_special_tokens=False))
            return strip_special_tokens(raw_s)
        return bytes(int(t) & 0x7F for t in token_ids).decode("ascii", errors="replace")

    def render_chat_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
    ) -> str:
        norm_msgs = validate_and_normalize_messages(messages)
        if self._chat_template is not None:
            eff_think = (False if tools else False) if enable_thinking is None else bool(enable_thinking)
            clean_tmpl = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", self._chat_template)
            env = Environment(
                loader=BaseLoader(),
                trim_blocks=True,
                lstrip_blocks=True,
                extensions=["jinja2.ext.loopcontrols"],
            )
            env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
            tmpl = env.from_string(clean_tmpl)
            return tmpl.render(
                messages=norm_msgs,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=eff_think,
                bos_token="",
                eos_token="",
            )
        lines = [f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}<|end|>" for m in norm_msgs]
        if add_generation_prompt:
            lines.append("<|assistant|>\n")
        return "\n".join(lines)
