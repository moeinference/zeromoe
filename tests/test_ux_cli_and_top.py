"""Unit tests for v0.6.0 UX: model aliases, `zmoe run`, `zmoe list`, and `zmoe top` ANSI TUI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zeromoe.cli import build_parser, main
from zeromoe.model_hub import list_local_slabs, resolve_model_target
from zeromoe.tui_top import render_top_frame


def test_resolve_model_target_aliases_hf_and_local(tmp_path: Path) -> None:
    # 1. Alias resolution (case-insensitive)
    slab, alias, hf_repo = resolve_model_target("Qwen3.6-35B-A3B", models_dir=tmp_path)
    assert alias is not None
    assert hf_repo == "mlx-community/Qwen3.6-35B-A3B-4bit"
    assert alias.mtp_repo == "Qwen/Qwen3.6-35B-A3B"
    assert slab == tmp_path / "qwen3.6-35b-a3b.zmoe"

    # 2. Arbitrary HF repo ID
    slab2, alias2, hf_repo2 = resolve_model_target("moeinference/Qwen4-35B-A3B", models_dir=tmp_path)
    assert alias2 is None
    assert hf_repo2 == "moeinference/Qwen4-35B-A3B"
    assert slab2 == tmp_path / "moeinference__qwen4-35b-a3b.zmoe"

    # 3. Existing local .zmoe directory
    local_slab = tmp_path / "custom.zmoe"
    local_slab.mkdir()
    (local_slab / "manifest.json").write_text("{}", encoding="utf-8")
    slab3, alias3, hf_repo3 = resolve_model_target(str(local_slab), models_dir=tmp_path)
    assert slab3 == local_slab
    assert alias3 is None
    assert hf_repo3 is None

    # 4. Unknown bare name raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        resolve_model_target("nonexistent-model-xyz", models_dir=tmp_path)


def test_list_local_slabs_reads_manifest_metadata(tmp_path: Path) -> None:
    from dataclasses import asdict

    from zeromoe.checkpoints import ExpertRecordLayout, ZMoeManifest

    sdir = tmp_path / "demo.zmoe"
    sdir.mkdir()
    m = ZMoeManifest(
        format_version=1,
        model_id="moeinference/demo-moe",
        model_type="qwen3_moe",
        num_layers=16,
        num_experts=64,
        top_k=8,
        hidden_dim=1024,
        moe_inter_dim=256,
        group_size=64,
        layout=asdict(ExpertRecordLayout.from_dims(1024, 256)),
        skipped_multimodal_tensors=0,
        classified_tensor_count=100,
        has_ple_table=False,
        ple_row_bytes=0,
        has_native_mtp=True,
        layer_types=["full_attention"] * 16,
        profile="M",
        zipf_order=[[0, 1, 2]],
    )
    m.save(sdir)
    items = list_local_slabs(models_dir=tmp_path)
    assert len(items) == 1
    assert items[0]["name"] == "demo.zmoe"
    assert items[0]["calibrated"] is True
    assert items[0]["has_native_mtp"] is True
    assert items[0]["profile"] == "M"


def test_render_top_frame_online_and_offline() -> None:
    offline = render_top_frame(
        None,
        url="http://127.0.0.1:8000",
        width=90,
        local_slabs=[],
        hw_info={"platform": "darwin", "device_name": "Apple M5", "ram_gb": 24.0, "vram_gb": 24.0, "ssd_gbps": 6.8},
    )
    assert "MoE Inference Lab" in offline
    assert "OFFLINE" in offline
    assert "Apple M5" in offline

    online = render_top_frame(
        {
            "model_id": "mlx-community/Qwen3.6-35B-A3B-4bit",
            "execution_mode": "mode_a_whole_graph",
            "spec_regime": "pcie_uva",
            "backend": "torch",
            "uptime_s": 42.5,
            "requests_served": 12,
            "total_tokens_generated": 1536,
            "last_tok_per_sec": 79.0,
            "last_prefill_ms": 286.1,
            "last_tokens_per_verify": 2.18,
            "hot_4bit_slots_per_layer": 170,
            "warm_2bit_slots_per_layer": 86,
            "tier0_hot_hits": 850,
            "tier1_warm_hits": 150,
            "tier2_ssd_hits": 0,
            "nvme_bytes_read": 0,
            "radix_matched_tokens": 624,
            "radix_computed_tokens": 376,
            "rss_gb": 11.4,
            "vram_allocated_gb": 13.5,
            "vram_total_gb": 22.5,
        },
        url="http://127.0.0.1:8000",
        tps_history=[62.7, 70.9, 79.0],
        width=92,
    )
    assert "LIVE" in online
    assert "79.00 tok/s" in online
    assert "62.4%" in online
    assert "13.50 / 22.50 GiB" in online


def test_cli_subcommands_run_list_top_parse_and_execute(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    ns = parser.parse_args(["run", "qwen3.6-35b", "--serve", "--port", "8080", "--profile", "M"])
    assert ns.command == "run"
    assert ns.model == "qwen3.6-35b"
    assert ns.serve is True
    assert ns.port == 8080

    rc = main(["list", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "aliases" in payload
    assert "qwen3.6-35b-a3b" in payload["aliases"]
    assert payload["aliases"]["qwen3.6-35b-a3b"]["prebuilt_zmoe_repo"] == "moeinference/Qwen3.6-35B-A3B-zmoe"


def test_cli_welcome_doctor_version_and_clean_errors(capsys: pytest.CaptureFixture[str]) -> None:
    from zeromoe import __version__

    assert __version__ == "1.0.0"

    # 1. Bare `zmoe` prints branded quick-start overview instead of argparse crash
    assert main([]) == 0
    welcome_out = capsys.readouterr().out
    assert "MoE Inference Lab" in welcome_out
    assert "ZeroMoE v1.0.0" in welcome_out
    assert "zmoe doctor" in welcome_out

    # 2. `zmoe doctor --json` and human-readable `zmoe doctor`
    assert main(["doctor", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["zeromoe_version"] == "1.0.0"
    assert doc["rust_abi3_extension"] is True
    assert "host_ram_gib" in doc["hardware"]

    assert main(["doctor"]) == 0
    assert "Environment Check" in capsys.readouterr().out

    # 3. Unknown model in `zmoe run` prints clean single-line error with exit code 1
    assert main(["run", "nonexistent-model-xyz"]) == 1
    err_out = capsys.readouterr().err
    assert "[ZeroMoE] Error:" in err_out
    assert "Traceback" not in err_out


def test_http_web_console_favicon_cors_and_cudagraph_prefill_guard() -> None:
    import asyncio
    from types import SimpleNamespace

    from zeromoe.models.cuda_graph import CUDAGraphDecodeMixin
    from zeromoe.serve.raw_http import RawAsyncHttpServer

    # 1. Non-speculative CUDAGraph guard: short 2..12 token prompts must fall through to eager prefill
    class _DummyGraphModel(CUDAGraphDecodeMixin):
        def __init__(self) -> None:
            self._cg_enabled = True
            self._cg_max_seq_len = 4096
            self._cg_max_spec_m = 12
            self._spec_hist_len = None
            self.blocks = []

        def seq_len(self) -> int:
            return 10

    dummy_m = _DummyGraphModel()
    assert dummy_m._try_replay_cuda_graph([1, 2, 3, 4]) is None

    # 2. RawAsyncHttpServer serves Web Console (`GET /`), light icon (`GET /favicon.svg`), and CORS (`OPTIONS`)
    fake_engine = SimpleNamespace(
        model=SimpleNamespace(
            manifest=SimpleNamespace(
                model_id="moeinference/Qwen3.6-35B-A3B-zmoe",
                model_type="qwen3_next",
                profile="M",
                num_layers=40,
                num_experts=256,
                top_k=8,
                hi_only=False,
            ),
            backend="mlx",
            is_mode_a=True,
            is_nested_4bit=True,
            pool=SimpleNamespace(
                policy="nested-4bit",
                hot_cap=128,
                warm_cap=128,
                telemetry=SimpleNamespace(
                    tier0_hot_hits=100,
                    tier1_warm_hits=20,
                    tier2_ssd_hits=0,
                    tier2_turbo_pruned=0,
                    lfu_promotions_to_4bit=0,
                    nvme_bytes_read=0,
                ),
            ),
        ),
        state_cache=SimpleNamespace(telemetry=SimpleNamespace(matched_tokens=64, computed_tokens=36)),
        survival_policy=SimpleNamespace(regime="pcie_uva"),
    )
    srv = RawAsyncHttpServer(fake_engine, tokenizer=None)  # type: ignore[arg-type]

    class _BufWriter:
        def __init__(self) -> None:
            self.buf = bytearray()

        def write(self, data: bytes) -> None:
            self.buf.extend(data)

        async def drain(self) -> None:
            return None

    async def _exercise() -> None:
        w_root = _BufWriter()
        await srv._dispatch("GET", "/", b"", w_root)  # type: ignore[arg-type]
        txt_root = w_root.buf.decode("utf-8")
        assert "HTTP/1.1 200 OK" in txt_root
        assert "Access-Control-Allow-Origin: *" in txt_root
        assert "MOE INFERENCE LAB · V1.0.0" in txt_root
        assert "Profile N" in txt_root
        assert "#F04E23" in txt_root

        w_icon = _BufWriter()
        await srv._dispatch("GET", "/favicon.svg", b"", w_icon)  # type: ignore[arg-type]
        txt_icon = w_icon.buf.decode("utf-8")
        assert "image/svg+xml" in txt_icon
        assert "<svg" in txt_icon

        w_opt = _BufWriter()
        await srv._dispatch("OPTIONS", "/v1/chat/completions", b"", w_opt)  # type: ignore[arg-type]
        txt_opt = w_opt.buf.decode("utf-8")
        assert "HTTP/1.1 204 No Content" in txt_opt
        assert "Access-Control-Allow-Methods: GET, POST, OPTIONS" in txt_opt

    asyncio.run(_exercise())
