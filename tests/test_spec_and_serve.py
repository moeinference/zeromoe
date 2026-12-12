"""End-to-End Tests for `HybridStateCache`, `CascadedSpecEngine`, `/v1` HTTP, `MCP stdio`, and `zmoe` CLI."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import pytest

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.cache import HybridStateCache
from zeromoe.cli import main as cli_main
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.models import HybridMoEModel
from zeromoe.serve import RawAsyncHttpServer, SlabTokenizer, run_mcp_stdio_loop
from zeromoe.speculate import CascadedSpecEngine, StaircaseConfidenceGate


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mlx", marks=pytest.mark.skipif(not HAS_MLX, reason="No MLX")),
        pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="No PyTorch")),
    ],
)
def test_cascaded_spec_engine_100_percent_greedy_parity_and_multi_branch_radix(
    tmp_path: Path,
    backend: str,
) -> None:
    slab_dir = tmp_path / f"qwen4_spec_{backend}.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    model_gt = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0, backend=backend)
    eng_gt = CascadedSpecEngine(model_gt, max_draft_tokens=0)

    # Repeated motif `[9, 10, 11, 12, 13]` in prompt exercises SuffixAutomaton matches too!
    prompt_a = [9, 10, 11, 12, 13, 21, 22, 23, 9, 10, 11]
    res_gt = eng_gt.generate(prompt_a, max_new_tokens=20, use_radix_cache=False)
    assert len(res_gt.output_tokens) == 20

    # 1. CascadedSpecEngine (SuffixAutomaton + NativeMTP with base_threshold=0.0 forcing multi-token drafts!)
    model_spec = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0, backend=backend)
    cache = HybridStateCache(block_size=4, max_slots=64)
    eng_spec = CascadedSpecEngine(
        model_spec,
        state_cache=cache,
        max_draft_tokens=11,
        max_mtp_draft_tokens=4,
        confidence_gate=StaircaseConfidenceGate(base_threshold=0.0, step_slope=0.0),
    )
    res_spec = eng_spec.generate(
        prompt_a, max_new_tokens=20, seed_reference_tokens=[*prompt_a, *res_gt.output_tokens[:6]]
    )
    assert res_spec.output_tokens == res_gt.output_tokens, "CascadedSpecEngine must match 1-tok greedy token-for-token!"
    assert (res_spec.suffix_drafted + res_spec.mtp_drafted) > 0

    # 2. Adversarial partial-accept + mid-window rejection drafter (forces O(1) GatedDeltaNet + QSA rollback!)
    step_counter = {"n": 0}

    def _adversarial_drafter(_h, _cur_tok: int, full_seq: list[int], max_k: int) -> list[int]:
        step_counter["n"] += 1
        emitted_so_far = len(full_seq) - len(prompt_a)
        # Propose 1 true token followed by 3 wrong tokens whenever possible!
        true_next = res_gt.output_tokens[emitted_so_far] if emitted_so_far < len(res_gt.output_tokens) else 0
        wrong = (true_next + 17) % model_spec.vocab_size
        return [true_next, wrong, wrong, wrong][:max_k]

    eng_adv = CascadedSpecEngine(
        model_spec,
        state_cache=cache,
        max_draft_tokens=7,
        max_mtp_draft_tokens=4,
        enable_suffix_automaton=False,
        external_drafter=_adversarial_drafter,
    )
    res_adv = eng_adv.generate(prompt_a, max_new_tokens=20)
    assert step_counter["n"] > 0
    assert res_adv.prefill_matched_tokens == 8  # First two 4-token blocks of prompt_a hit HybridStateCache!
    assert res_adv.output_tokens == res_gt.output_tokens

    # 3. Multi-agent Radix+DeltaNet fork: Fork B shares 8-token prefix with Prompt A, then diverges!
    prompt_b = [*prompt_a[:8], 55, 56, 57]
    res_gt_b = eng_gt.generate(prompt_b, max_new_tokens=12, use_radix_cache=False)
    res_fork_b = eng_spec.generate(prompt_b, max_new_tokens=12)
    assert res_fork_b.prefill_matched_tokens == 8
    assert res_fork_b.output_tokens == res_gt_b.output_tokens

    # Re-query Fork A after Fork B to prove HybridStateCache retained BOTH hybrid branches simultaneously!
    res_revisit_a = eng_spec.generate(prompt_a, max_new_tokens=12)
    assert res_revisit_a.prefill_matched_tokens == 8
    assert res_revisit_a.output_tokens == res_gt.output_tokens[:12]


def test_raw_http_v1_chat_passthrough_sse_and_400_multimodal_rejection(tmp_path: Path) -> None:
    slab_dir = tmp_path / "qwen4_http.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)
    model = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0)
    tok = SlabTokenizer(slab_dir, vocab_size=model.vocab_size)
    engine = CascadedSpecEngine(model, state_cache=HybridStateCache(block_size=4))
    app = RawAsyncHttpServer(engine, tok)

    async def _run_http_checks() -> None:
        server = await asyncio.start_server(app.handle_client, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        async def _raw_req(method: str, path: str, body: dict | None = None) -> tuple[int, str]:
            r, w = await asyncio.open_connection("127.0.0.1", port)
            payload = json.dumps(body).encode("utf-8") if body is not None else b""
            req = (
                f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n"
            ).encode("latin-1") + payload
            w.write(req)
            await w.drain()
            raw_resp = await r.read()
            w.close()
            await w.wait_closed()
            hdr_b, body_b = raw_resp.split(b"\r\n\r\n", 1)
            status_code = int(hdr_b.splitlines()[0].split()[1])
            return status_code, body_b.decode("utf-8")

        async with server:
            st_health, b_health = await _raw_req("GET", "/health")
            assert st_health == 200
            assert json.loads(b_health)["status"] == "ok"

            # Valid text/code chat request
            st_chat, b_chat = await _raw_req(
                "POST",
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "def add(a, b):"}], "max_tokens": 8},
            )
            assert st_chat == 200
            parsed = json.loads(b_chat)
            assert parsed["usage"]["completion_tokens"] == 8

            # SSE streaming request
            st_sse, b_sse = await _raw_req(
                "POST",
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "def add(a, b):"}], "max_tokens": 6, "stream": True},
            )
            assert st_sse == 200
            assert "data: [DONE]" in b_sse

            # Multimodal image_url content block MUST be rejected with HTTP 400!
            st_mm, b_mm = await _raw_req(
                "POST",
                "/v1/chat/completions",
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "What is in this screenshot?"},
                                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                            ],
                        }
                    ]
                },
            )
            assert st_mm == 400
            assert json.loads(b_mm)["error"]["code"] == "multimodal_disabled"

    asyncio.run(_run_http_checks())


def test_mcp_stdio_jsonrpc_roundtrip_and_cli_plan_bench(tmp_path: Path) -> None:
    slab_dir = tmp_path / "qwen4_mcp.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)
    model = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0)
    tok = SlabTokenizer(slab_dir, vocab_size=model.vocab_size)
    engine = CascadedSpecEngine(model, state_cache=HybridStateCache(block_size=4))

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "zeromoe_edit_file_fast",
                "arguments": {
                    "instruction": "Add type hints",
                    "original_code": "def f(x):\n    return x + 1\n",
                    "max_tokens": 10,
                },
            },
        },
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "zeromoe_status", "arguments": {}}},
    ]
    in_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    out_buf = io.StringIO()
    run_mcp_stdio_loop(engine, tok, in_stream=in_buf, out_stream=out_buf)

    responses = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(responses) == 4
    assert responses[0]["result"]["serverInfo"]["name"] == "zeromoe-mcp"
    assert len(responses[1]["result"]["tools"]) == 3
    assert len(responses[2]["result"]["content"][0]["text"]) > 0
    status_payload = json.loads(responses[3]["result"]["content"][0]["text"])
    assert status_payload["model_type"] == "qwen4_moe"

    # Exercise `zmoe plan` and `zmoe bench --verify-ppl --json-out`
    assert cli_main(["plan", str(slab_dir)]) == 0
    bench_json = tmp_path / "bench_report.json"
    assert cli_main(["bench", str(slab_dir), "--max-tokens", "10", "--verify-ppl", "--json-out", str(bench_json)]) == 0
    report = json.loads(bench_json.read_text(encoding="utf-8"))
    assert "eval_perplexity" in report
    assert report["eval_perplexity"] > 1.0


def test_qwen36_xml_tool_call_parsing_and_multiturn_jinja_normalization(tmp_path: Path) -> None:
    from zeromoe.serve.tokenizer_jinja import SlabTokenizer, parse_qwen_response

    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filePath": {"type": "string"},
                        "oldString": {"type": "string"},
                        "replaceAll": {"type": "boolean"},
                        "offset": {"type": "integer"},
                    },
                },
            },
        }
    ]
    raw_out = (
        "<think>\nchecking indentation\n</think>\n\n"
        "Updating the handler now.\n"
        "<tool_call>\n"
        "<function=edit>\n"
        "<parameter=filePath>\n/content/app.py\n</parameter>\n"
        "<parameter=oldString>\n    return x + 1\n</parameter>\n"
        "<parameter=replaceAll>\ntrue\n</parameter>\n"
        "<parameter=offset>\n12\n</parameter>\n"
        "</function>\n"
        "</tool_call><|im_end|>"
    )
    content, reasoning, tcs = parse_qwen_response(raw_out, tools=tools)
    assert content == "Updating the handler now."
    assert reasoning == "checking indentation"
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "edit"
    parsed_args = json.loads(tcs[0]["function"]["arguments"])
    assert parsed_args["filePath"] == "/content/app.py"
    assert parsed_args["oldString"] == "    return x + 1"  # 4-space Python indent preserved!
    assert parsed_args["replaceAll"] is True
    assert parsed_args["offset"] == 12

    # Verify multi-turn Jinja2 rendering with stringified OpenAI `arguments` + mid-turn `system` note
    sdir = tmp_path / "jinja_tok"
    sdir.mkdir()
    (sdir / "chat_template.jinja").write_text(
        "{%- for m in messages -%}"
        "{%- if m.role == 'system' and not loop.first -%}{{ raise_exception('bad sys') }}{%- endif -%}"
        "[{{ m.role }}:{{ m.content }}]"
        "{%- if m.tool_calls -%}"
        "{%- for tc in m.tool_calls -%}"
        "{%- for k, v in tc.function.arguments|items -%}({{ k }}={{ v }}){%- endfor -%}"
        "{%- endfor -%}"
        "{%- endif -%}"
        "{%- endfor -%}",
        encoding="utf-8",
    )
    tok = SlabTokenizer(sdir)
    rendered = tok.render_chat_prompt(
        [
            {"role": "developer", "content": "You are OpenCode."},
            {"role": "user", "content": "Run tests"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "1 passed"},
            {"role": "system", "content": "Plan mode reminder"},
        ],
        tools=tools,
    )
    assert "(cmd=pytest)" in rendered
    assert "[System Note]" in rendered
