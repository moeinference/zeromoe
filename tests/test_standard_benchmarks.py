"""Tests for Standard Public Benchmarks (`HumanEval`, `MT-Bench`, `SPEED-Bench`, `Zeta`, `SWE`) & `/v1` SSE Client."""

from __future__ import annotations

import json
from pathlib import Path

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.bench import (
    PUBLIC_SUITES,
    load_suite_samples,
    run_suite_endpoint,
    run_suite_inprocess,
)
from zeromoe.cli import main as cli_main
from zeromoe.models import HybridMoEModel
from zeromoe.serve import SlabTokenizer
from zeromoe.speculate import MoESpecEngine


def test_standard_suites_offline_loaders_and_inprocess_runner(tmp_path: Path) -> None:
    for suite in PUBLIC_SUITES:
        samples = load_suite_samples(suite, limit=2, offline=True)
        assert len(samples) >= 1
        assert all(s.turns for s in samples)

    slab_dir = tmp_path / "qwen4_bench.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)

    assert cli_main(["calibrate", str(slab_dir), "--reorder"]) == 0

    model = HybridMoEModel.from_zmoe(slab_dir, profile="L", memory_budget_gb=4.0)
    tok = SlabTokenizer(slab_dir, vocab_size=model.vocab_size)
    engine = MoESpecEngine(model)

    mt_samples = load_suite_samples("mt-bench", limit=2, offline=True)
    summary = run_suite_inprocess(engine, tok, mt_samples, suite_name="mt-bench", max_new_tokens=6)
    assert summary.num_samples == 2
    assert summary.num_turns == 4
    assert summary.total_completion_tokens == 24
    # Turn 2 of each MT-Bench sample reuses Turn 1's prefix in HybridStateCache!
    assert summary.prefix_cache_hit_pct > 0.0

    zeta_samples = load_suite_samples("zeta-edit", limit=1, offline=True)
    z_sum = run_suite_inprocess(engine, tok, zeta_samples, suite_name="zeta-edit", max_new_tokens=6)
    assert z_sum.num_turns == 1
    assert z_sum.total_completion_tokens == 6


def test_openai_v1_sse_endpoint_benchmark_harness(tmp_path: Path) -> None:
    import threading

    from zeromoe.serve.raw_http import OpenAIConnectorServer

    slab_dir = tmp_path / "qwen4_sse_bench.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)
    model = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=4.0)
    tok = SlabTokenizer(slab_dir, vocab_size=model.vocab_size)
    engine = MoESpecEngine(model)
    httpd = OpenAIConnectorServer(("127.0.0.1", 0), engine, tok)
    port = int(httpd.server_address[1])
    endpoint = f"http://127.0.0.1:{port}/v1"
    err_box: list[BaseException] = []

    def _client_worker() -> None:
        try:
            he_samples = load_suite_samples("humaneval", limit=2, offline=True)
            ep_sum = run_suite_endpoint(
                endpoint,
                he_samples,
                suite_name="humaneval",
                max_new_tokens=6,
            )
            assert ep_sum.num_samples == 2
            assert ep_sum.num_turns == 2
            assert ep_sum.total_completion_tokens == 12
            assert ep_sum.mean_ttft_ms > 0.0

            json_out = tmp_path / "ep_bench.json"
            md_out = tmp_path / "ep_bench.md"
            rc = cli_main(
                [
                    "bench",
                    "--endpoint",
                    endpoint,
                    "--suite",
                    "speed-bench",
                    "--limit",
                    "1",
                    "--max-tokens",
                    "5",
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                ]
            )
            assert rc == 0
            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            assert parsed["suites"][0]["suite"] == "speed-bench"
            assert parsed["suites"][0]["total_completion_tokens"] == 5
            assert "| `speed-bench` |" in md_out.read_text(encoding="utf-8")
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
