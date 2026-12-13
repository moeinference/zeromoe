"""TDD tests for Milestone 4 Tasks 19 & 20:
- Task 19A: Anthropic `/v1/messages` & `/v1/messages/count_tokens` (SSE streaming, tool calls, thinking, stop_sequences)
- Task 19B: Zero-config coding agent launchers (`zmoe claude`, `zmoe codex`, `zmoe opencode`)
- Task 19C: `<10 us` `JsonPdaDraftMasker` grammar-assisted lossless JSON/tool draft masker
- Task 20: Standardized `zmoe bench run` reproducible benchmark suite (JSON schema, parity, PPL/KLD)
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.cache import HybridStateCache
from zeromoe.cli import main as cli_main
from zeromoe.models import HybridMoEModel
from zeromoe.serve import SlabTokenizer
from zeromoe.serve.raw_http import OpenAIConnectorServer
from zeromoe.speculate import CascadedSpecEngine


def _parse_anthropic_sse(raw_sse: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse `event: <name>\\ndata: <json>\\n\\n` frames from an Anthropic SSE stream."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_sse.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_type = ""
        data_obj: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_type = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_obj = json.loads(line.split(":", 1)[1].strip())
        if ev_type:
            events.append((ev_type, data_obj))
    return events


def _http_json(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers=req_headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8")


def test_anthropic_messages_non_stream_stream_sse_tool_calls_and_count_tokens(tmp_path: Path) -> None:
    """Task 19A: Verify `/v1/messages` & `/v1/messages/count_tokens` streaming/non-streaming + tool calls."""
    slab_dir = tmp_path / "qwen4_anth.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)
    model = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0)
    tok = SlabTokenizer(slab_dir, vocab_size=model.vocab_size)

    # Scripted engine wrapper around real model metadata to test deterministic tool-call + stop_sequences + live model
    real_engine = CascadedSpecEngine(model, state_cache=HybridStateCache(block_size=4))

    scripted_reply: dict[str, str | None] = {"text": None}
    last_prompt_decoded: dict[str, str] = {"prompt": ""}

    class _ScriptableEngineProxy:
        def __init__(self, inner: CascadedSpecEngine) -> None:
            self._inner = inner
            self.model = inner.model
            self.state_cache = inner.state_cache
            self.survival_policy = inner.survival_policy

        def generate(self, prompt_tokens: list[int], **kwargs: Any) -> Any:
            last_prompt_decoded["prompt"] = tok.decode(prompt_tokens)
            if scripted_reply["text"] is None:
                return self._inner.generate(prompt_tokens, **kwargs)
            out_ids = tok.encode(scripted_reply["text"])
            max_new = int(kwargs.get("max_new_tokens", 128))
            on_tok = kwargs.get("on_tokens")
            stop_check = kwargs.get("stop_check")
            emitted: list[int] = []
            for tid in out_ids[:max_new]:
                emitted.append(tid)
                if on_tok is not None:
                    on_tok([tid])
                if stop_check is not None and stop_check(emitted):
                    break
            return SimpleNamespace(
                output_tokens=emitted,
                prefill_matched_tokens=0,
                prefill_ms=3.5,
                decode_ms=10.0,
                tok_per_sec=120.0,
                mean_tokens_per_verify=2.5,
            )

    proxy_engine = _ScriptableEngineProxy(real_engine)
    httpd = OpenAIConnectorServer(("127.0.0.1", 0), proxy_engine, tok)  # type: ignore[arg-type]
    port = int(httpd.server_address[1])
    err_box: list[BaseException] = []

    def _client_worker() -> None:
        try:
            tools_schema = [
                {
                    "name": "read_file",
                    "description": "Read file contents from workspace",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}},
                        "required": ["path"],
                    },
                }
            ]

            # 1. `/v1/messages/count_tokens` reflects system blocks + tools schema injection
            st_c1, b_c1 = _http_json(
                port,
                "POST",
                "/v1/messages/count_tokens",
                {"messages": [{"role": "user", "content": "Hello"}]},
            )
            assert st_c1 == 200
            base_toks = json.loads(b_c1)["input_tokens"]
            assert base_toks > 0

            st_c2, b_c2 = _http_json(
                port,
                "POST",
                "/v1/messages/count_tokens",
                {
                    "system": [{"type": "text", "text": "You are Claude Code running on ZeroMoE."}],
                    "tools": tools_schema,
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "Inspect main.py"}]},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "Reading file."},
                                {
                                    "type": "tool_use",
                                    "id": "toolu_01abc",
                                    "name": "read_file",
                                    "input": {"path": "main.py", "max_lines": 50},
                                },
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "toolu_01abc",
                                    "content": "def main():\n    return 0\n",
                                }
                            ],
                        },
                    ],
                },
            )
            assert st_c2 == 200
            with_tools_toks = json.loads(b_c2)["input_tokens"]
            assert with_tools_toks > base_toks + 40

            # 2. Live real-model non-streaming `/v1/messages` (`max_tokens` hit -> `stop_reason == "max_tokens"`)
            st_live, b_live = _http_json(
                port,
                "POST",
                "/v1/messages",
                {
                    "model": "qwen4-35b",
                    "system": "Be concise.",
                    "messages": [{"role": "user", "content": "def f(x):"}],
                    "max_tokens": 6,
                    "temperature": 0.0,
                },
            )
            assert st_live == 200
            msg_live = json.loads(b_live)
            assert msg_live["type"] == "message"
            assert msg_live["role"] == "assistant"
            assert msg_live["stop_reason"] == "max_tokens"
            assert msg_live["usage"]["output_tokens"] == 6
            assert msg_live["usage"]["input_tokens"] > 0
            assert isinstance(msg_live["content"], list) and len(msg_live["content"]) >= 1

            # 3. Streaming SSE `/v1/messages` with multi-turn `tool_result`, `<tools>` injection,
            #    and `<tool_call>` delta
            scripted_reply["text"] = (
                'Checking config now.<tool_call>{"name": "read_file", '
                '"arguments": {"path": "pyproject.toml", "max_lines": 20}}</tool_call>'
            )
            st_sse, raw_sse = _http_json(
                port,
                "POST",
                "/v1/messages",
                {
                    "model": "qwen4-35b",
                    "system": [{"type": "text", "text": "Use tools carefully."}],
                    "tools": tools_schema,
                    "max_tokens": 256,
                    "stream": True,
                    "messages": [
                        {"role": "user", "content": "Read pyproject.toml"},
                    ],
                },
            )
            assert st_sse == 200
            assert "<tools>" in last_prompt_decoded["prompt"]
            assert "read_file" in last_prompt_decoded["prompt"]

            events = _parse_anthropic_sse(raw_sse)
            ev_names = [e[0] for e in events]
            assert ev_names[0] == "message_start"
            assert ev_names[-2] == "message_delta"
            assert ev_names[-1] == "message_stop"
            assert "content_block_start" in ev_names
            assert "content_block_delta" in ev_names
            assert "content_block_stop" in ev_names

            # Reconstruct streamed text and streamed tool_use JSON from SSE deltas
            streamed_text = ""
            tool_name = ""
            tool_json_parts: list[str] = []
            for ename, payload in events:
                if ename == "content_block_start":
                    cb = payload["content_block"]
                    if cb["type"] == "tool_use":
                        tool_name = cb["name"]
                        assert cb["id"].startswith("toolu_")
                elif ename == "content_block_delta":
                    delta = payload["delta"]
                    if delta["type"] == "text_delta":
                        streamed_text += delta["text"]
                    elif delta["type"] == "input_json_delta":
                        tool_json_parts.append(delta["partial_json"])

            assert streamed_text.strip() == "Checking config now."
            assert "<tool_call>" not in streamed_text
            assert tool_name == "read_file"
            assert json.loads("".join(tool_json_parts)) == {"path": "pyproject.toml", "max_lines": 20}

            msg_delta = events[-2][1]
            assert msg_delta["delta"]["stop_reason"] == "tool_use"
            assert msg_delta["usage"]["output_tokens"] > 0

            # 4. `stop_sequences` truncation & `stop_reason` handling
            scripted_reply["text"] = "Result: 42</answer> trailing ignored text"
            st_stop, b_stop = _http_json(
                port,
                "POST",
                "/v1/messages",
                {
                    "model": "qwen4-35b",
                    "messages": [{"role": "user", "content": "Compute 6*7"}],
                    "max_tokens": 128,
                    "stop_sequences": ["</answer>"],
                    "stream": False,
                },
            )
            assert st_stop == 200
            msg_stop = json.loads(b_stop)
            assert msg_stop["content"][0]["text"] == "Result: 42"
            assert msg_stop["stop_reason"] == "stop_sequence"
            assert msg_stop["stop_sequence"] == "</answer>"

            # 5. Multimodal rejection on `/v1/messages` -> HTTP 400
            st_mm, b_mm = _http_json(
                port,
                "POST",
                "/v1/messages",
                {
                    "model": "qwen4-35b",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": "image/png", "data": "AA=="},
                                }
                            ],
                        }
                    ],
                    "max_tokens": 16,
                },
            )
            assert st_mm == 400
            assert "error" in json.loads(b_mm)

            # 6. Streaming SSE `/v1/messages` with `<think>plan</think>answer <` must flush trailing `<`
            scripted_reply["text"] = "<think>plan</think>answer <"
            st_th, raw_th = _http_json(
                port,
                "POST",
                "/v1/messages",
                {
                    "model": "qwen4-35b",
                    "messages": [{"role": "user", "content": "Think and answer"}],
                    "max_tokens": 64,
                    "stream": True,
                },
            )
            assert st_th == 200
            th_events = _parse_anthropic_sse(raw_th)
            th_thinking = ""
            th_text = ""
            for ename, payload in th_events:
                if ename == "content_block_delta":
                    delta = payload["delta"]
                    if delta["type"] == "thinking_delta":
                        th_thinking += delta["thinking"]
                    elif delta["type"] == "text_delta":
                        th_text += delta["text"]
            assert th_thinking == "plan"
            assert th_text == "answer <"
        except BaseException as exc:
            err_box.append(exc)
        finally:
            httpd.shutdown()

    t = threading.Thread(target=_client_worker, daemon=True)
    t.start()
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        t.join(timeout=5)
    if err_box:
        raise err_box[0]


def test_agent_launchers_dry_run_env_and_live_server_reuse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Task 19B: Verify `zmoe claude`, `zmoe codex`, `zmoe opencode` env injection and server lifecycle."""
    from zeromoe.agent_launchers import build_agent_env, launch_agent

    # 1. Direct environment builder unit checks
    claude_env = build_agent_env("claude", model="qwen4-35b", port=8411)
    assert claude_env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8411"
    assert claude_env["ANTHROPIC_AUTH_TOKEN"] == "zeromoe-local"
    assert claude_env["ANTHROPIC_MODEL"] == "qwen4-35b"

    for oai_agent in ("codex", "opencode"):
        oai_env = build_agent_env(oai_agent, model="qwen4-35b", port=8412)
        assert oai_env["OPENAI_BASE_URL"] == "http://127.0.0.1:8412/v1"
        assert oai_env["OPENAI_API_KEY"] == "zeromoe-local"

    # 2. CLI `--dry-run-env` subcommands for `claude`, `codex`, and `opencode`
    assert cli_main(["claude", "qwen4-35b", "--port", "8510", "--dry-run-env"]) == 0
    out_claude = json.loads(capsys.readouterr().out)
    assert out_claude["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8510"
    assert out_claude["env"]["ANTHROPIC_AUTH_TOKEN"] == "zeromoe-local"
    assert out_claude["env"]["ANTHROPIC_MODEL"] == "qwen4-35b"

    assert cli_main(["codex", "qwen4-35b", "--port", "8511", "--dry-run-env"]) == 0
    out_codex = json.loads(capsys.readouterr().out)
    assert out_codex["env"]["OPENAI_BASE_URL"] == "http://127.0.0.1:8511/v1"
    assert out_codex["env"]["OPENAI_API_KEY"] == "zeromoe-local"

    assert cli_main(["opencode", "qwen4-35b", "--port", "8512", "--dry-run-env"]) == 0
    out_opencode = json.loads(capsys.readouterr().out)
    assert out_opencode["env"]["OPENAI_BASE_URL"] == "http://127.0.0.1:8512/v1"
    assert out_opencode["env"]["OPENAI_API_KEY"] == "zeromoe-local"

    # 3. Auto-boot local ZeroMoE server when port is not running, verify `/health` inside child, then reuse test
    slab_dir = tmp_path / "qwen4_launcher.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    observed_calls: list[dict[str, Any]] = []

    def _fake_runner(cmd: list[str], env: dict[str, str], **_: Any) -> SimpleNamespace:
        base_url = env.get("ANTHROPIC_BASE_URL") or env["OPENAI_BASE_URL"].removesuffix("/v1")
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        observed_calls.append({"cmd": cmd, "env": env, "health": health})
        return SimpleNamespace(returncode=0)

    rc = launch_agent(
        "claude",
        str(slab_dir),
        port=0,
        agent_args=["--", "--print", "hello"],
        runner=_fake_runner,
        which_fn=lambda name: f"/usr/local/bin/{name}",
    )
    assert rc == 0
    assert len(observed_calls) == 1
    assert observed_calls[0]["cmd"] == ["/usr/local/bin/claude", "--print", "hello"]
    assert observed_calls[0]["health"]["status"] == "ok"
    assert observed_calls[0]["env"]["ANTHROPIC_AUTH_TOKEN"] == "zeromoe-local"


def test_json_pda_draft_masker_grammar_soundness_and_sub_10us_latency(tmp_path: Path) -> None:
    """Task 19C: Verify `JsonPdaDraftMasker` RFC 8259 syntax masking, `<10 us` lookup, and lossless target parity."""
    from zeromoe.speculate.json_pda_mask import JsonPdaDraftMasker

    base_tokens = [
        "<eos>",
        " ",
        "  ",
        "\n",
        "{",
        "}",
        "[",
        "]",
        ":",
        ",",
        '"',
        '{"',
        '": ',
        '", "',
        '"}',
        "true",
        "false",
        "null",
        "truefalse",
        "-",
        "0",
        "01",
        "1",
        "42",
        ".5",
        "3.14",
        "1.",
        "1.,",
        "1e5",
        "1e+",
        "1e+}",
        "name",
        "path",
        "count",
        "items",
        "app.py",
        '\\"',
        "\\n",
        "\\q",
        "\\u0041",
        "\\u004G",
        ",}",
        "]}",
        "def ",
        "import ",
        "<tool_call>",
    ]
    # Pad vocabulary to 2,048 realistic identifier/word tokens to benchmark indexing & step speed
    vocab = list(base_tokens) + [f"word_{i}" for i in range(2048 - len(base_tokens))]
    tok_to_id = {s: i for i, s in enumerate(vocab)}

    masker = JsonPdaDraftMasker(vocab, eos_token_ids={0}, require_root_object=True)

    # 1. Root object start: `{`, `{"`, and whitespace are valid; `[` / `"name"` / `true` / `def ` are invalid
    m0 = masker.valid_token_mask()
    assert m0[tok_to_id["{"]]
    assert m0[tok_to_id['{"']]
    assert m0[tok_to_id[" "]]
    assert not m0[tok_to_id["["]]
    assert not m0[tok_to_id["true"]]
    assert not m0[tok_to_id["def "]]
    assert not m0[tok_to_id["<eos>"]]

    # 2. Step through `{"name": "app.py", "count": 42, "items": [true, null]}`
    st = masker.initial_state
    st = masker.advance_token_id(tok_to_id['{"'], st)
    assert st is not None
    # Inside key string: printable words & valid escapes allowed, raw `\n` and invalid `\q` / `\u004G` rejected!
    m_key = masker.valid_token_mask(st)
    assert m_key[tok_to_id["name"]]
    assert m_key[tok_to_id['\\"']]
    assert m_key[tok_to_id["\\u0041"]]
    assert not m_key[tok_to_id["\n"]]
    assert not m_key[tok_to_id["\\q"]]
    assert not m_key[tok_to_id["\\u004G"]]

    st = masker.advance_token_id(tok_to_id["name"], st)
    assert st is not None
    st = masker.advance_token_id(tok_to_id['": '], st)
    assert st is not None

    # Value position: `"`, `{`, `[`, `true`, `false`, `null`, `0`, `42`, `3.14` allowed;
    # `01`, `1.,`, `1e+}`, `truefalse`, `}` rejected!
    m_val = masker.valid_token_mask(st)
    assert m_val[tok_to_id['"']]
    assert m_val[tok_to_id["{"]]
    assert m_val[tok_to_id["["]]
    assert m_val[tok_to_id["true"]]
    assert m_val[tok_to_id["0"]]
    assert m_val[tok_to_id["3.14"]]
    assert not m_val[tok_to_id["01"]]
    assert not m_val[tok_to_id["1.,"]]
    assert not m_val[tok_to_id["1e+}"]]
    assert not m_val[tok_to_id["truefalse"]]
    assert not m_val[tok_to_id["}"]]

    # Live fractional prefix `1.` requires digits next and rejects delimiters / EOS
    st_dot = masker.advance_token_id(tok_to_id["1."], st)
    assert st_dot is not None
    m_dot = masker.valid_token_mask(st_dot)
    assert m_dot[tok_to_id["42"]]
    assert not m_dot[tok_to_id[","]]
    assert not m_dot[tok_to_id["}"]]
    assert not m_dot[tok_to_id["<eos>"]]

    # Complete object: `"app.py", "count": 42, "items": [true, null]}`
    pieces = ('"', "app.py", '", "', "count", '": ', "42", ",", ' "', "items", '": ', "[", "true", ",", "null", "]}")
    for piece in pieces:
        if piece in tok_to_id:
            st = masker.advance_token_id(tok_to_id[piece], st)
        else:
            st = masker.advance_text(piece, st)
        assert st is not None, f"Unexpected rejection on piece {piece!r}"

    assert masker.is_complete(st)
    m_done = masker.valid_token_mask(st)
    assert m_done[tok_to_id["<eos>"]]
    assert m_done[tok_to_id[" "]]
    assert not m_done[tok_to_id["{"]]
    assert not m_done[tok_to_id[","]]

    # Trailing comma rejection: `{"name": 1,}` must be rejected!
    st_tc = masker.advance_text('{"name": 1,', masker.initial_state)
    assert st_tc is not None
    assert not masker.valid_token_mask(st_tc)[tok_to_id["}"]]

    # Top-B draft candidate filtering
    filtered = masker.filter_candidates(
        [tok_to_id["def "], tok_to_id["01"], tok_to_id["42"], tok_to_id["true"]],
        state=masker.advance_text('{"k": ', masker.initial_state),
    )
    assert filtered == [tok_to_id["42"], tok_to_id["true"]]

    # 3. Performance budget: uncached step `< 50 us` and cached lookup `< 10 us`
    masker.clear_cache()
    probe_states = [
        masker.initial_state,
        masker.advance_text("{", masker.initial_state),
        masker.advance_text('{"a"', masker.initial_state),
        masker.advance_text('{"a":', masker.initial_state),
        masker.advance_text('{"a": "hi"', masker.initial_state),
        masker.advance_text('{"a": [1', masker.initial_state),
    ]
    valid_states = [s for s in probe_states if s is not None]
    t_uncached0 = time.perf_counter()
    for s in valid_states:
        _ = masker.valid_token_mask(s)
    uncached_us = ((time.perf_counter() - t_uncached0) * 1e6) / len(valid_states)
    assert uncached_us < 50.0, f"Uncached JsonPdaDraftMasker step took {uncached_us:.2f} us (limit 50 us)"

    iters = 2000
    t_cached0 = time.perf_counter()
    for i in range(iters):
        _ = masker.valid_token_mask(valid_states[i % len(valid_states)])
    cached_us = ((time.perf_counter() - t_cached0) * 1e6) / iters
    assert cached_us < 10.0, f"Cached JsonPdaDraftMasker lookup took {cached_us:.2f} us (limit 10 us)"

    # 4. Lossless target verification invariance when used as draft-only masker in `CascadedSpecEngine`
    slab_dir = tmp_path / "qwen4_pda.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)
    model_1 = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0)
    tok = SlabTokenizer(slab_dir, vocab_size=model_1.vocab_size)
    eng_gt = CascadedSpecEngine(model_1, max_draft_tokens=0)
    prompt_ids = [12, 13, 14, 15, 16, 12, 13]
    res_gt = eng_gt.generate(prompt_ids, max_new_tokens=12, use_radix_cache=False)

    slab_vocab = [tok.decode([i]) for i in range(model_1.vocab_size)]
    slab_masker = JsonPdaDraftMasker(slab_vocab, eos_token_ids=tok.eos_token_ids, require_root_object=True)
    eng_pda = CascadedSpecEngine(model_1, max_draft_tokens=6)
    res_pda = eng_pda.generate(
        prompt_ids,
        max_new_tokens=12,
        use_radix_cache=False,
        json_pda_masker=slab_masker,
    )
    assert res_pda.output_tokens == res_gt.output_tokens


def test_zmoe_bench_run_emits_verified_schema(tmp_path: Path) -> None:
    """Task 20: Verify `zmoe bench run` CLI & `run_standardized_benchmark` strict JSON report schema."""
    slab_dir = tmp_path / "qwen4_std_bench.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)
    out_json = tmp_path / "std_bench_report.json"

    eval_text = (
        "Mixture of Experts architectures route each token to a sparse top-k subset of feed-forward networks, "
        "decoupling parameter capacity from per-token FLOPs and memory bandwidth requirements during decoding."
    )
    rc = cli_main(
        [
            "bench",
            "run",
            str(slab_dir),
            "--profiles",
            "L,N,M,S",
            "--runs",
            "3",
            "--ctx-lengths",
            "24,48",
            "--max-tokens",
            "8",
            "--verify-parity",
            "--ppl-eval-text",
            eval_text,
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))

    # Top-level provenance & hardware keys
    assert isinstance(report["git_sha"], str) and len(report["git_sha"]) >= 4
    assert isinstance(report["timestamp_utc"], str) and report["timestamp_utc"].endswith("Z")

    hw = report["hardware"]
    assert isinstance(hw["chip"], str) and len(hw["chip"]) > 0
    assert hw["host_ram_gib"] > 0.0
    assert hw["vram_gib"] >= 0.0
    assert hw["memory_bandwidth_gbps"] > 0.0

    # Model & bpw metadata
    mdl = report["model"]
    assert mdl["family"] == "qwen4_moe"
    assert mdl["profile"] in {"L", "N", "M", "S"}
    assert 2.0 <= mdl["effective_bpw"] <= 5.0

    # Warmup strictly recorded and positive
    assert report["warmup_ms"] > 0.0

    # Runs (>= 3 per context length) + mean/std summary
    runs = report["runs"]
    assert isinstance(runs, list) and len(runs) >= 6  # 3 runs x 2 ctx_lengths
    for r in runs:
        assert r["prefill_tok_s"] > 0.0
        assert r["decode_tok_s"] > 0.0
        assert r["ttft_ms"] > 0.0
        assert r["tok_s_per_100gbps"] > 0.0
        assert r["tpv"] >= 1.0
        assert r["peak_vram_mib"] >= 0.0
        assert r["peak_rss_mib"] > 0.0

    summ = report["runs_summary"]
    assert summ["num_runs"] == 3
    for metric in (
        "prefill_tok_s",
        "decode_tok_s",
        "ttft_ms",
        "tok_s_per_100gbps",
        "tpv",
        "peak_vram_mib",
        "peak_rss_mib",
    ):
        assert "mean" in summ[metric] and "std" in summ[metric]

    # Deterministic greedy parity certification
    parity = report["parity"]
    assert parity["prompts_total"] >= 3
    assert parity["prompts_matched"] == parity["prompts_total"]
    assert parity["deterministic_exact_match_ratio"] == 1.0

    # Quality (PPL + KLD vs Profile L reference) across all requested profiles
    qual = report["quality"]
    assert qual["wikitext2_ppl"] > 1.0
    assert qual["mean_kld_vs_ref"] >= 0.0

    prof_map = report["profile_reports"]
    assert set(prof_map.keys()) == {"L", "N", "M", "S"}
    assert prof_map["L"]["model"]["effective_bpw"] == 4.5
    assert prof_map["S"]["model"]["effective_bpw"] == 2.5
    assert prof_map["L"]["quality"]["mean_kld_vs_ref"] == pytest.approx(0.0, abs=1e-5)
    assert prof_map["S"]["quality"]["mean_kld_vs_ref"] >= 0.0


def test_bench_run_maps_nfast_and_m3_before_ensure_model_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 20 + v2 fix: preserve `M3`/`N-FAST` through `ensure_model_ready` and `from_zmoe`."""
    from zeromoe import bench_suite
    from zeromoe.checkpoints import normalize_checkpoint_profile

    slab_dir = tmp_path / "qwen4_profile_map.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    seen_profiles: list[str | None] = []
    orig_ensure = bench_suite.ensure_model_ready

    def _wrapped_ensure(target: str, *, profile: str | None = None, **kwargs: Any) -> Path:
        seen_profiles.append(profile)
        if profile is not None:
            normalize_checkpoint_profile(profile)
        return orig_ensure(str(slab_dir), profile=profile, **kwargs)

    monkeypatch.setattr(bench_suite, "ensure_model_ready", _wrapped_ensure)

    rep_m3 = bench_suite.run_standardized_benchmark(
        "qwen4-35b",
        profiles=["M3"],
        runs=1,
        ctx_lengths=[16],
        max_new_tokens=4,
    )
    rep_nf = bench_suite.run_standardized_benchmark(
        "qwen4-35b",
        profiles=["N-FAST"],
        runs=1,
        ctx_lengths=[16],
        max_new_tokens=4,
    )
    assert seen_profiles == ["M3", "N-FAST"]
    assert rep_m3["model"]["profile"] == "M3"
    assert rep_nf["model"]["profile"] == "N-FAST"
