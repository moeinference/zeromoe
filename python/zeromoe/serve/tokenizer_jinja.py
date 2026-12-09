"""Zero-Commodity Tokenizer & Verbatim `chat_template.jinja` Passthrough.

Strictly rejects multimodal content blocks (`image_url`, `image`, `input_audio`) in `v0.1.0`
and performs ZERO regex/XML/JSON post-parsing of `<think>` or `tool_calls`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment


class MultimodalNotSupportedError(ValueError):
    """Raised (`HTTP 400`) when a request contains image, video, or audio content blocks in `v0.1.0`."""


FORBIDDEN_CONTENT_TYPES = {"image", "image_url", "input_image", "audio", "input_audio", "video", "video_url"}


def validate_and_normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reject multimodal blocks with `MultimodalNotSupportedError` and flatten text-array blocks."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for blk in content:
                if isinstance(blk, dict):
                    btype = str(blk.get("type", "")).lower()
                    if btype in FORBIDDEN_CONTENT_TYPES or "image_url" in blk:
                        raise MultimodalNotSupportedError(
                            f"ZeroMoE v0.1.0 is strictly text/code-only; unsupported multimodal content block {btype!r}"
                        )
                    if btype == "text" or "text" in blk:
                        parts.append(str(blk.get("text", "")))
                elif isinstance(blk, str):
                    parts.append(blk)
            new_msg = dict(msg)
            new_msg["content"] = "".join(parts)
            cleaned.append(new_msg)
        else:
            cleaned.append(msg)
    return cleaned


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

        cfg_path = sdir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            t_cfg = cfg.get("text_config", cfg)
            eos = t_cfg.get("eos_token_id")
            if isinstance(eos, int):
                self.eos_token_ids.add(eos)
            elif isinstance(eos, list):
                self.eos_token_ids.update(int(x) for x in eos)

    def encode(self, text: str) -> list[int]:
        if self._tok is not None:
            return [int(x) for x in self._tok.encode(text).ids]
        # Deterministic byte-level fallback for synthetic unit-test `.zmoe` slabs
        raw = [int(b) % max(1, self.vocab_size) for b in text.encode("utf-8")]
        return raw if raw else [0]

    def decode(self, token_ids: list[int]) -> str:
        if self._tok is not None:
            return str(self._tok.decode([int(t) for t in token_ids], skip_special_tokens=False))
        return bytes(int(t) & 0x7F for t in token_ids).decode("ascii", errors="replace")

    def render_chat_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
    ) -> str:
        norm_msgs = validate_and_normalize_messages(messages)
        if self._chat_template is not None:
            env = Environment(loader=BaseLoader(), trim_blocks=True, lstrip_blocks=True)
            env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
            tmpl = env.from_string(self._chat_template)
            return tmpl.render(
                messages=norm_msgs,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                bos_token="",
                eos_token="",
            )
        # Minimal fallback template when checkpoint omits chat_template.jinja
        lines = [f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}<|end|>" for m in norm_msgs]
        if add_generation_prompt:
            lines.append("<|assistant|>\n")
        return "\n".join(lines)
